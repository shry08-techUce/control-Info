use crate::nlp::classifier::AlternativePrediction;
use crate::nlp::classify_label::TokenLabel;
use crate::nlp::label_manager::LabelManager;
use crate::token::Token;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::collections::VecDeque;
use std::env;
use std::ffi::OsString;
use std::fmt;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

const DEFAULT_TIMEOUT_MS: u64 = 60_000;
const STDERR_HISTORY_LINES: usize = 16;

static REQUEST_SEQUENCE: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PythonPredictionError {
    pub code: String,
    pub message: String,
    pub diagnostics: Option<String>,
}

impl PythonPredictionError {
    fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            diagnostics: None,
        }
    }

    fn with_diagnostics(
        code: impl Into<String>,
        message: impl Into<String>,
        diagnostics: Option<String>,
    ) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            diagnostics,
        }
    }
}

impl fmt::Display for PythonPredictionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}: {}", self.code, self.message)?;
        if let Some(diagnostics) = &self.diagnostics {
            write!(formatter, " (Python stderr: {diagnostics})")?;
        }
        Ok(())
    }
}

impl std::error::Error for PythonPredictionError {}

#[derive(Debug, Clone)]
pub struct PythonPredictorConfig {
    pub python_executable: OsString,
    pub script_path: PathBuf,
    pub working_directory: PathBuf,
    pub model_choice: String,
    pub timeout: Duration,
    pub expected_model_version: Option<u64>,
}

impl PythonPredictorConfig {
    pub fn from_environment() -> Result<Self, PythonPredictionError> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let model_choice = match env::var("OG_MODEL_CHOICE") {
            Ok(value) => value,
            Err(env::VarError::NotPresent) => "approved".into(),
            Err(error) => {
                return Err(PythonPredictionError::new(
                    "invalid_configuration",
                    format!("Unable to read OG_MODEL_CHOICE: {error}"),
                ));
            }
        };
        if !matches!(model_choice.as_str(), "approved" | "candidate") {
            return Err(PythonPredictionError::new(
                "invalid_configuration",
                "OG_MODEL_CHOICE must be 'approved' or 'candidate'.",
            ));
        }

        let executable = env::var_os("OG_PYTHON_EXECUTABLE")
            .or_else(|| env::var_os("PYTHON"))
            .unwrap_or_else(|| OsString::from("python"));
        let script_path = env::var_os("OG_PREDICTOR_SCRIPT")
            .map(PathBuf::from)
            .unwrap_or_else(|| root.join("scripts").join("predict_model.py"));
        if !script_path.is_file() {
            return Err(PythonPredictionError::new(
                "predictor_script_unavailable",
                format!(
                    "Python predictor script not found: {}",
                    script_path.display()
                ),
            ));
        }

        let timeout_ms = match env::var("OG_PREDICTION_TIMEOUT_MS") {
            Ok(value) => value.parse::<u64>().map_err(|error| {
                PythonPredictionError::new(
                    "invalid_configuration",
                    format!("OG_PREDICTION_TIMEOUT_MS must be a positive integer: {error}"),
                )
            })?,
            Err(env::VarError::NotPresent) => DEFAULT_TIMEOUT_MS,
            Err(error) => {
                return Err(PythonPredictionError::new(
                    "invalid_configuration",
                    format!("Unable to read OG_PREDICTION_TIMEOUT_MS: {error}"),
                ));
            }
        };
        if timeout_ms == 0 {
            return Err(PythonPredictionError::new(
                "invalid_configuration",
                "OG_PREDICTION_TIMEOUT_MS must be greater than zero.",
            ));
        }

        let metadata_name = if model_choice == "candidate" {
            "candidate_model_metadata.json"
        } else {
            "model_metadata.json"
        };
        let metadata_path = root.join("models").join(metadata_name);
        let metadata: serde_json::Value =
            serde_json::from_slice(&fs::read(&metadata_path).map_err(|error| {
                PythonPredictionError::new(
                    "model_metadata_unavailable",
                    format!("Unable to read {}: {error}", metadata_path.display()),
                )
            })?)
            .map_err(|error| {
                PythonPredictionError::new(
                    "invalid_model_metadata",
                    format!("Unable to parse {}: {error}", metadata_path.display()),
                )
            })?;
        let expected_model_version = metadata
            .get("model_version")
            .and_then(serde_json::Value::as_u64)
            .filter(|version| *version > 0)
            .ok_or_else(|| {
                PythonPredictionError::new(
                    "invalid_model_metadata",
                    "Model metadata has no positive integer model_version.",
                )
            })?;

        Ok(Self {
            python_executable: executable,
            script_path,
            working_directory: root,
            model_choice,
            timeout: Duration::from_millis(timeout_ms),
            expected_model_version: Some(expected_model_version),
        })
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct PythonTokenRequest {
    pub text: String,
    pub original: String,
    pub position: usize,
    pub token_type: String,
    pub start_index: usize,
    pub end_index: usize,
    pub start_char: usize,
    pub end_char: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct PredictionRequest {
    pub request_id: String,
    pub text: String,
    pub context: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_version: Option<u64>,
    pub tokens: Vec<PythonTokenRequest>,
}

#[derive(Debug, Clone)]
pub struct PredictionFeedback {
    pub token: String,
    pub corrected_token: Option<String>,
    pub context: String,
    pub predicted_label: TokenLabel,
    pub corrected_label: Option<TokenLabel>,
    pub confidence: f32,
    pub model_version: u64,
    pub is_correct: bool,
    pub label_definition: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FeedbackSubmissionRequest {
    pub action: &'static str,
    pub request_id: String,
    pub token: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub corrected_token: Option<String>,
    pub context: String,
    pub predicted_label: TokenLabel,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub corrected_label: Option<TokenLabel>,
    pub confidence: f32,
    pub model_version: u64,
    pub is_correct: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label_definition: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ResponseStatus {
    Success,
    PartialSuccess,
    Error,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TokenResponseStatus {
    Success,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResponseError {
    pub code: String,
    pub message: String,
    #[serde(default)]
    pub index: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PythonTokenPrediction {
    #[serde(default)]
    pub token: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub original: Option<String>,
    #[serde(default)]
    pub position: Option<usize>,
    #[serde(default)]
    pub label: Option<TokenLabel>,
    #[serde(default)]
    pub suggested_label: Option<TokenLabel>,
    #[serde(default)]
    pub confidence: Option<f32>,
    #[serde(default)]
    pub alternatives: Vec<AlternativePrediction>,
    #[serde(default)]
    pub status: Option<TokenResponseStatus>,
    #[serde(default)]
    pub error: Option<ResponseError>,
    #[serde(default)]
    pub token_info: Option<PythonTokenInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PythonTokenInfo {
    pub text: String,
    pub original: String,
    pub position: usize,
    pub token_type: String,
    pub start_index: usize,
    pub end_index: usize,
    pub start_char: usize,
    pub end_char: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PredictionResponse {
    #[serde(default)]
    pub request_id: Option<String>,
    #[serde(default)]
    pub model_version: Option<u64>,
    pub status: ResponseStatus,
    #[serde(default)]
    pub predictions: Vec<PythonTokenPrediction>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub results: Vec<PythonTokenPrediction>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence_threshold: Option<f32>,
    #[serde(default)]
    pub errors: Vec<ResponseError>,
    #[serde(default)]
    pub error: Option<ResponseError>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FeedbackSubmissionResponse {
    #[serde(default)]
    pub request_id: Option<String>,
    #[serde(default)]
    pub model_version: Option<u64>,
    pub status: ResponseStatus,
    #[serde(default)]
    pub feedback_id: Option<String>,
    #[serde(default)]
    pub feedback_status: Option<String>,
    #[serde(default)]
    pub duplicate: bool,
    #[serde(default)]
    pub conflict: bool,
    #[serde(default)]
    pub training_eligible: bool,
    #[serde(default)]
    pub errors: Vec<ResponseError>,
    #[serde(default)]
    pub error: Option<ResponseError>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PredictionMetrics {
    pub requests: u64,
    pub process_starts: u64,
    pub process_restarts: u64,
    pub last_startup_duration: Option<Duration>,
    pub last_request_duration: Option<Duration>,
    pub total_request_duration: Duration,
}

enum ReaderMessage {
    Line(String),
    EndOfStream,
    Error(String),
}

struct RunningPython {
    child: Child,
    write_requests: SyncSender<Vec<u8>>,
    write_results: Receiver<Result<(), String>>,
    responses: Receiver<ReaderMessage>,
    stderr: Arc<Mutex<VecDeque<String>>>,
}

impl Drop for RunningPython {
    fn drop(&mut self) {
        if !matches!(self.child.try_wait(), Ok(Some(_))) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

struct PythonWorker {
    config: PythonPredictorConfig,
    process: Option<RunningPython>,
    metrics: PredictionMetrics,
}

impl PythonWorker {
    fn new(config: PythonPredictorConfig) -> Self {
        Self {
            config,
            process: None,
            metrics: PredictionMetrics::default(),
        }
    }

    fn lock(predictor: &PythonPredictor) -> MutexGuard<'_, PythonWorker> {
        predictor
            .worker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn start(&mut self) -> Result<(), PythonPredictionError> {
        let startup_started = Instant::now();
        let mut child = Command::new(&self.config.python_executable)
            .arg("-u")
            .arg(&self.config.script_path)
            .arg("--model")
            .arg(&self.config.model_choice)
            .current_dir(&self.config.working_directory)
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| {
                PythonPredictionError::new(
                    "python_start_failed",
                    format!(
                        "Unable to start Python executable '{}': {error}",
                        Path::new(&self.config.python_executable).display()
                    ),
                )
            })?;

        let Some(stdin) = child.stdin.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(PythonPredictionError::new(
                "python_start_failed",
                "Python process did not provide a stdin pipe.",
            ));
        };
        let Some(stdout) = child.stdout.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(PythonPredictionError::new(
                "python_start_failed",
                "Python process did not provide a stdout pipe.",
            ));
        };
        let Some(stderr) = child.stderr.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(PythonPredictionError::new(
                "python_start_failed",
                "Python process did not provide a stderr pipe.",
            ));
        };

        let (response_sender, responses) = mpsc::sync_channel(8);
        thread::Builder::new()
            .name("python-prediction-stdout".into())
            .spawn(move || read_stdout(stdout, response_sender))
            .map_err(|error| {
                let _ = child.kill();
                let _ = child.wait();
                PythonPredictionError::new(
                    "python_start_failed",
                    format!("Unable to start Python stdout reader: {error}"),
                )
            })?;
        let (write_requests, write_receiver) = mpsc::sync_channel(1);
        let (write_sender, write_results) = mpsc::sync_channel(1);
        thread::Builder::new()
            .name("python-prediction-stdin".into())
            .spawn(move || write_stdin(stdin, write_receiver, write_sender))
            .map_err(|error| {
                let _ = child.kill();
                let _ = child.wait();
                PythonPredictionError::new(
                    "python_start_failed",
                    format!("Unable to start Python stdin writer: {error}"),
                )
            })?;
        let stderr_history = Arc::new(Mutex::new(VecDeque::new()));
        let stderr_for_reader = Arc::clone(&stderr_history);
        thread::Builder::new()
            .name("python-prediction-stderr".into())
            .spawn(move || read_stderr(stderr, stderr_for_reader))
            .map_err(|error| {
                let _ = child.kill();
                let _ = child.wait();
                PythonPredictionError::new(
                    "python_start_failed",
                    format!("Unable to start Python stderr reader: {error}"),
                )
            })?;

        self.metrics.process_starts += 1;
        if self.metrics.process_starts > 1 {
            self.metrics.process_restarts += 1;
        }
        self.metrics.last_startup_duration = Some(startup_started.elapsed());
        self.process = Some(RunningPython {
            child,
            write_requests,
            write_results,
            responses,
            stderr: stderr_history,
        });
        Ok(())
    }

    fn ensure_running(&mut self) -> Result<(), PythonPredictionError> {
        if self.process.is_none() {
            self.start()?;
        }
        Ok(())
    }

    fn stop(&mut self) {
        self.process = None;
    }

    fn diagnostics(&self) -> Option<String> {
        let process = self.process.as_ref()?;
        let history = process
            .stderr
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if history.is_empty() {
            None
        } else {
            Some(history.iter().cloned().collect::<Vec<_>>().join("\n"))
        }
    }

    fn exchange(
        &mut self,
        request: &PredictionRequest,
        request_tokens: &[PythonTokenRequest],
    ) -> Result<PredictionResponse, PythonPredictionError> {
        self.track_request(|worker, deadline| {
            let serialized = serde_json::to_vec(request).map_err(|error| {
                PythonPredictionError::new(
                    "request_serialization_failed",
                    format!("Unable to serialize Python request: {error}"),
                )
            })?;
            let line = worker.exchange_line(serialized, deadline)?;
            let response: PredictionResponse = worker.deserialize_response(&line)?;
            let is_error_response = response.status == ResponseStatus::Error;
            if let Err(error) = validate_response(
                &response,
                request,
                request_tokens,
                worker.config.expected_model_version,
            ) {
                if is_error_response {
                    return Err(PythonPredictionError::with_diagnostics(
                        error.code,
                        error.message,
                        worker.diagnostics(),
                    ));
                }
                worker.stop();
                return Err(error);
            }
            Ok(response)
        })
    }

    fn exchange_feedback(
        &mut self,
        request: &FeedbackSubmissionRequest,
    ) -> Result<FeedbackSubmissionResponse, PythonPredictionError> {
        self.track_request(|worker, deadline| {
            let serialized = serde_json::to_vec(request).map_err(|error| {
                PythonPredictionError::new(
                    "request_serialization_failed",
                    format!("Unable to serialize feedback request: {error}"),
                )
            })?;
            let line = worker.exchange_line(serialized, deadline)?;
            let response: FeedbackSubmissionResponse = worker.deserialize_response(&line)?;
            let is_error_response = response.status == ResponseStatus::Error;
            if let Err(error) =
                validate_feedback_response(&response, request, worker.config.expected_model_version)
            {
                if is_error_response {
                    return Err(PythonPredictionError::with_diagnostics(
                        error.code,
                        error.message,
                        worker.diagnostics(),
                    ));
                }
                worker.stop();
                return Err(error);
            }
            Ok(response)
        })
    }

    fn track_request<T>(
        &mut self,
        operation: impl FnOnce(&mut Self, Instant) -> Result<T, PythonPredictionError>,
    ) -> Result<T, PythonPredictionError> {
        let started = Instant::now();
        self.metrics.requests += 1;
        let result = started
            .checked_add(self.config.timeout)
            .ok_or_else(|| {
                PythonPredictionError::new(
                    "invalid_configuration",
                    "Request timeout exceeds the supported duration.",
                )
            })
            .and_then(|deadline| operation(self, deadline));
        let elapsed = started.elapsed();
        self.metrics.last_request_duration = Some(elapsed);
        self.metrics.total_request_duration += elapsed;
        result
    }

    fn exchange_line(
        &mut self,
        serialized: Vec<u8>,
        deadline: Instant,
    ) -> Result<String, PythonPredictionError> {
        self.ensure_running()?;
        if Instant::now() >= deadline {
            self.stop();
            return Err(PythonPredictionError::new(
                "prediction_timeout",
                format!(
                    "Python did not start within {} ms; the process was stopped.",
                    self.config.timeout.as_millis()
                ),
            ));
        }

        let write_result = match self.process.as_ref() {
            Some(process) => process
                .write_requests
                .send(serialized)
                .map_err(|error| error.to_string())
                .and_then(|()| {
                    process
                        .write_results
                        .recv_timeout(remaining_time(deadline))
                        .map_err(|error| error.to_string())?
                }),
            None => Err("Python process stopped before request could be sent.".into()),
        };
        if let Err(error) = write_result {
            if Instant::now() >= deadline {
                self.stop();
                return Err(PythonPredictionError::new(
                    "prediction_timeout",
                    format!(
                        "Python did not accept the request within {} ms; the process was stopped.",
                        self.config.timeout.as_millis()
                    ),
                ));
            }
            let diagnostics = self.diagnostics();
            self.stop();
            return Err(PythonPredictionError::with_diagnostics(
                "python_broken_pipe",
                format!("Unable to send request to Python: {error}"),
                diagnostics,
            ));
        }

        let message = match self.process.as_ref() {
            Some(process) => process.responses.recv_timeout(remaining_time(deadline)),
            None => {
                return Err(PythonPredictionError::new(
                    "python_process_exited",
                    "Python process stopped before returning a response.",
                ));
            }
        };
        match message {
            Ok(ReaderMessage::Line(line)) => Ok(line),
            Ok(ReaderMessage::EndOfStream) => {
                let status = self
                    .process
                    .as_mut()
                    .and_then(|process| process.child.try_wait().ok().flatten());
                let diagnostics = self.diagnostics();
                self.stop();
                Err(PythonPredictionError::with_diagnostics(
                    "python_process_exited",
                    format!("Python closed stdout before responding (exit status: {status:?})."),
                    diagnostics,
                ))
            }
            Ok(ReaderMessage::Error(message)) => {
                let diagnostics = self.diagnostics();
                self.stop();
                Err(PythonPredictionError::with_diagnostics(
                    "python_output_read_failed",
                    message,
                    diagnostics,
                ))
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                self.stop();
                Err(PythonPredictionError::new(
                    "prediction_timeout",
                    format!(
                        "Python did not complete the request within {} ms; the process was stopped.",
                        self.config.timeout.as_millis()
                    ),
                ))
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                let diagnostics = self.diagnostics();
                self.stop();
                Err(PythonPredictionError::with_diagnostics(
                    "python_process_exited",
                    "Python response channel closed unexpectedly.",
                    diagnostics,
                ))
            }
        }
    }

    fn deserialize_response<T: DeserializeOwned>(
        &mut self,
        line: &str,
    ) -> Result<T, PythonPredictionError> {
        serde_json::from_str(line.trim()).map_err(|error| {
            let diagnostics = self.diagnostics();
            self.stop();
            PythonPredictionError::with_diagnostics(
                "invalid_python_response",
                format!("Python returned malformed JSON: {error}"),
                diagnostics,
            )
        })
    }
}

pub struct PythonPredictor {
    worker: Mutex<PythonWorker>,
}

impl PythonPredictor {
    pub fn new(config: PythonPredictorConfig) -> Self {
        Self {
            worker: Mutex::new(PythonWorker::new(config)),
        }
    }

    pub fn predict_tokens(
        &self,
        tokens: &[Token],
        text: &str,
    ) -> Result<PredictionResponse, PythonPredictionError> {
        let request_tokens = tokens
            .iter()
            .map(|token| PythonTokenRequest {
                text: token.original.clone(),
                original: token.original.clone(),
                position: token.position,
                token_type: format!("{:?}", token.token_type),
                start_index: token.start_index,
                end_index: token.end_index,
                start_char: token.start_char,
                end_char: token.end_char,
            })
            .collect();
        self.predict_token_requests(request_tokens, text)
    }

    fn predict_token_requests(
        &self,
        tokens: Vec<PythonTokenRequest>,
        text: &str,
    ) -> Result<PredictionResponse, PythonPredictionError> {
        let request_id = format!(
            "rust-{}-{}",
            std::process::id(),
            REQUEST_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        );
        let mut worker = PythonWorker::lock(self);
        let request = PredictionRequest {
            request_id,
            text: text.to_owned(),
            context: text.to_owned(),
            model_version: worker.config.expected_model_version,
            tokens,
        };
        let request_tokens = &request.tokens;
        worker.exchange(&request, request_tokens)
    }

    pub fn submit_feedback(
        &self,
        feedback: PredictionFeedback,
    ) -> Result<FeedbackSubmissionResponse, PythonPredictionError> {
        validate_feedback_input(&feedback)?;
        let request_id = format!(
            "rust-{}-{}",
            std::process::id(),
            REQUEST_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        );
        let mut worker = PythonWorker::lock(self);
        if worker
            .config
            .expected_model_version
            .is_some_and(|version| version != feedback.model_version)
        {
            return Err(PythonPredictionError::new(
                "model_version_mismatch",
                "Feedback model_version does not match the configured prediction model.",
            ));
        }
        let request = FeedbackSubmissionRequest {
            action: "submit_feedback",
            request_id,
            token: feedback.token,
            corrected_token: feedback.corrected_token,
            context: feedback.context,
            predicted_label: feedback.predicted_label,
            corrected_label: feedback.corrected_label,
            confidence: feedback.confidence,
            model_version: feedback.model_version,
            is_correct: feedback.is_correct,
            label_definition: feedback.label_definition,
        };
        worker.exchange_feedback(&request)
    }

    pub fn metrics(&self) -> PredictionMetrics {
        PythonWorker::lock(self).metrics.clone()
    }

    pub fn process_id(&self) -> Option<u32> {
        PythonWorker::lock(self)
            .process
            .as_ref()
            .map(|process| process.child.id())
    }
}

fn global_predictor() -> Result<&'static PythonPredictor, PythonPredictionError> {
    static PREDICTOR: std::sync::OnceLock<Result<PythonPredictor, PythonPredictionError>> =
        std::sync::OnceLock::new();
    match PREDICTOR
        .get_or_init(|| PythonPredictorConfig::from_environment().map(PythonPredictor::new))
    {
        Ok(predictor) => Ok(predictor),
        Err(error) => Err(error.clone()),
    }
}

pub fn predict_structured_tokens(
    tokens: &[Token],
    text: &str,
) -> Result<PredictionResponse, PythonPredictionError> {
    global_predictor()?.predict_tokens(tokens, text)
}

pub fn submit_prediction_feedback(
    feedback: PredictionFeedback,
) -> Result<FeedbackSubmissionResponse, PythonPredictionError> {
    global_predictor()?.submit_feedback(feedback)
}

pub fn classify_tokens(tokens: Vec<String>, context: &str) -> Result<serde_json::Value, String> {
    let predictor = global_predictor().map_err(|error| error.to_string())?;
    let request_tokens = tokens
        .into_iter()
        .enumerate()
        .map(|(position, token)| PythonTokenRequest {
            text: token.clone(),
            original: token,
            position,
            token_type: "Word".into(),
            start_index: 0,
            end_index: 0,
            start_char: 0,
            end_char: 0,
        })
        .collect();
    let response = predictor
        .predict_token_requests(request_tokens, context)
        .map_err(|error| error.to_string())?;
    serde_json::to_value(response).map_err(|error| error.to_string())
}

fn registered_labels() -> Result<HashSet<String>, PythonPredictionError> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("dataset")
        .join("labels.csv");
    LabelManager::load_from_path(&path)
        .map(|manager| {
            manager
                .labels
                .into_iter()
                .filter(|label| label.status.eq_ignore_ascii_case("active"))
                .map(|label| label.name)
                .collect()
        })
        .map_err(|error| PythonPredictionError::new("label_registry_unavailable", error))
}

fn validate_registered_label(
    label: &TokenLabel,
    active_labels: &HashSet<String>,
) -> Result<(), PythonPredictionError> {
    if label == &TokenLabel::Unknown || active_labels.contains(label.as_str()) {
        Ok(())
    } else {
        Err(PythonPredictionError::new(
            "unsupported_label",
            format!(
                "Label '{}' is not active in the shared registry.",
                label.as_str()
            ),
        ))
    }
}

fn validate_feedback_input(feedback: &PredictionFeedback) -> Result<(), PythonPredictionError> {
    if feedback.token.trim().is_empty() || feedback.token.len() > 2048 {
        return Err(PythonPredictionError::new(
            "invalid_feedback",
            "Feedback token must be non-empty and no longer than 2048 bytes.",
        ));
    }
    if feedback.context.len() > 20_000 {
        return Err(PythonPredictionError::new(
            "invalid_feedback",
            "Feedback context exceeds 20000 bytes.",
        ));
    }
    if !feedback.confidence.is_finite() || !(0.0..=1.0).contains(&feedback.confidence) {
        return Err(PythonPredictionError::new(
            "invalid_feedback",
            "Feedback confidence must be finite and between 0 and 1.",
        ));
    }
    if feedback.model_version == 0 {
        return Err(PythonPredictionError::new(
            "invalid_feedback",
            "Feedback model_version must be positive.",
        ));
    }
    let active_labels = registered_labels()?;
    validate_registered_label(&feedback.predicted_label, &active_labels)?;
    if feedback.is_correct
        && feedback
            .corrected_label
            .as_ref()
            .is_some_and(|label| label != &feedback.predicted_label)
    {
        return Err(PythonPredictionError::new(
            "invalid_feedback",
            "A confirmed correct prediction cannot have a different corrected label.",
        ));
    }
    if !feedback.is_correct && feedback.corrected_label.is_none() {
        return Err(PythonPredictionError::new(
            "invalid_feedback",
            "Incorrect predictions require a corrected label.",
        ));
    }
    Ok(())
}

fn validate_feedback_response(
    response: &FeedbackSubmissionResponse,
    request: &FeedbackSubmissionRequest,
    expected_model_version: Option<u64>,
) -> Result<(), PythonPredictionError> {
    if response.request_id.as_deref() != Some(request.request_id.as_str()) {
        return Err(PythonPredictionError::new(
            "request_id_mismatch",
            "Python feedback response request_id did not match the sent request.",
        ));
    }
    if response.status == ResponseStatus::Error {
        let error = response.error.as_ref().or_else(|| response.errors.first());
        return Err(match error {
            Some(error) => PythonPredictionError::new(error.code.clone(), error.message.clone()),
            None => PythonPredictionError::new(
                "feedback_submission_failed",
                "Python returned a feedback error without error details.",
            ),
        });
    }
    if response.status != ResponseStatus::Success
        || response.error.is_some()
        || !response.errors.is_empty()
    {
        return Err(PythonPredictionError::new(
            "invalid_feedback_response",
            "Python returned an inconsistent feedback response status.",
        ));
    }
    if response.model_version != Some(request.model_version)
        || expected_model_version.is_some_and(|version| response.model_version != Some(version))
    {
        return Err(PythonPredictionError::new(
            "model_version_mismatch",
            "Python feedback response model_version did not match the request.",
        ));
    }
    if !response
        .feedback_id
        .as_deref()
        .is_some_and(|id| !id.trim().is_empty())
    {
        return Err(PythonPredictionError::new(
            "invalid_feedback_response",
            "Python feedback response omitted feedback_id.",
        ));
    }
    if !response.feedback_status.as_deref().is_some_and(|status| {
        matches!(
            status,
            "pending" | "approved" | "rejected" | "unsupported_label"
        )
    }) {
        return Err(PythonPredictionError::new(
            "invalid_feedback_response",
            "Python feedback response omitted a valid feedback status.",
        ));
    }
    if response.training_eligible && response.feedback_status.as_deref() != Some("approved") {
        return Err(PythonPredictionError::new(
            "invalid_feedback_response",
            "Unapproved feedback cannot be reported as training eligible.",
        ));
    }
    Ok(())
}

fn validate_response(
    response: &PredictionResponse,
    request: &PredictionRequest,
    request_tokens: &[PythonTokenRequest],
    expected_model_version: Option<u64>,
) -> Result<(), PythonPredictionError> {
    if response.request_id.as_deref() != Some(request.request_id.as_str()) {
        return Err(PythonPredictionError::new(
            "request_id_mismatch",
            "Python response request_id did not match the sent request.",
        ));
    }

    if response.status == ResponseStatus::Error {
        let error = response.error.as_ref().or_else(|| response.errors.first());
        return Err(match error {
            Some(error) => PythonPredictionError::new(error.code.clone(), error.message.clone()),
            None => PythonPredictionError::new(
                "python_prediction_failed",
                "Python returned an error response without error details.",
            ),
        });
    }
    if response.error.is_some() {
        return Err(PythonPredictionError::new(
            "invalid_response_status",
            "Python returned error details with a non-error status.",
        ));
    }
    if response
        .confidence_threshold
        .is_some_and(|threshold| !threshold.is_finite() || !(0.0..=1.0).contains(&threshold))
    {
        return Err(PythonPredictionError::new(
            "invalid_confidence_threshold",
            "Python returned an invalid confidence threshold.",
        ));
    }
    if !response.results.is_empty() && response.results != response.predictions {
        return Err(PythonPredictionError::new(
            "inconsistent_results",
            "Python results compatibility field does not match predictions.",
        ));
    }

    let Some(model_version) = response.model_version else {
        return Err(PythonPredictionError::new(
            "missing_model_version",
            "Python success response did not include a model version.",
        ));
    };
    if model_version == 0
        || expected_model_version.is_some_and(|expected| expected != model_version)
    {
        return Err(PythonPredictionError::new(
            "model_version_mismatch",
            format!(
                "Python returned model version {model_version}, expected {:?}.",
                expected_model_version
            ),
        ));
    }
    if response.predictions.len() != request_tokens.len() {
        return Err(PythonPredictionError::new(
            "prediction_count_mismatch",
            format!(
                "Python returned {} predictions for {} input tokens.",
                response.predictions.len(),
                request_tokens.len()
            ),
        ));
    }

    let active_labels = registered_labels()?;
    let mut token_errors = 0;
    for (index, (prediction, token)) in response.predictions.iter().zip(request_tokens).enumerate()
    {
        let token_info_matches = prediction.token_info.as_ref().is_some_and(|token_info| {
            token_info.text == token.text
                && token_info.original == token.original
                && token_info.position == token.position
                && token_info.token_type == token.token_type
                && token_info.start_index == token.start_index
                && token_info.end_index == token.end_index
                && token_info.start_char == token.start_char
                && token_info.end_char == token.end_char
        });
        if prediction.token.as_deref() != Some(token.original.as_str())
            || prediction.original.as_deref() != Some(token.original.as_str())
            || prediction.text.as_deref() != Some(token.text.as_str())
            || prediction.position != Some(token.position)
            || !token_info_matches
        {
            return Err(PythonPredictionError::new(
                "token_mismatch",
                format!("Python prediction {index} did not match its input token."),
            ));
        }

        match prediction.status {
            Some(TokenResponseStatus::Success) => {
                if prediction.error.is_some() {
                    return Err(PythonPredictionError::new(
                        "invalid_prediction",
                        format!("Python prediction {index} contains error details on success."),
                    ));
                }
                let Some(confidence) = prediction.confidence else {
                    return Err(PythonPredictionError::new(
                        "missing_confidence",
                        format!("Python prediction {index} omitted confidence."),
                    ));
                };
                if !confidence.is_finite() || !(0.0..=1.0).contains(&confidence) {
                    return Err(PythonPredictionError::new(
                        "invalid_confidence",
                        format!("Python prediction {index} has invalid confidence."),
                    ));
                }
                let Some(label) = prediction.label.as_ref() else {
                    return Err(PythonPredictionError::new(
                        "invalid_prediction",
                        format!("Python prediction {index} omitted its label."),
                    ));
                };
                let Some(suggested_label) = prediction.suggested_label.as_ref() else {
                    return Err(PythonPredictionError::new(
                        "invalid_prediction",
                        format!("Python prediction {index} omitted its suggested label."),
                    ));
                };
                for response_label in std::iter::once(label)
                    .chain(std::iter::once(suggested_label))
                    .chain(
                        prediction
                            .alternatives
                            .iter()
                            .map(|alternative| &alternative.label),
                    )
                {
                    validate_registered_label(response_label, &active_labels).map_err(|error| {
                        PythonPredictionError::new("invalid_python_response", error.message)
                    })?;
                }
                for alternative in &prediction.alternatives {
                    if !alternative.confidence.is_finite()
                        || !(0.0..=1.0).contains(&alternative.confidence)
                    {
                        return Err(PythonPredictionError::new(
                            "invalid_alternative_confidence",
                            format!("Python prediction {index} has an invalid alternative."),
                        ));
                    }
                }
            }
            Some(TokenResponseStatus::Error) => {
                if prediction.error.is_none() {
                    return Err(PythonPredictionError::new(
                        "invalid_token_error",
                        format!("Python prediction {index} omitted error details."),
                    ));
                }
                token_errors += 1;
            }
            None => {
                return Err(PythonPredictionError::new(
                    "invalid_prediction",
                    format!("Python prediction {index} omitted its status."),
                ));
            }
        }
    }

    match response.status {
        ResponseStatus::Success if token_errors > 0 || !response.errors.is_empty() => {
            Err(PythonPredictionError::new(
                "invalid_response_status",
                "Python marked a response successful while reporting errors.",
            ))
        }
        ResponseStatus::PartialSuccess if response.errors.is_empty() => {
            Err(PythonPredictionError::new(
                "invalid_response_status",
                "Python marked a response partial without reporting errors.",
            ))
        }
        _ => Ok(()),
    }
}

fn read_stdout(stdout: ChildStdout, sender: SyncSender<ReaderMessage>) {
    let mut reader = BufReader::new(stdout);
    loop {
        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) => {
                let _ = sender.send(ReaderMessage::EndOfStream);
                return;
            }
            Ok(_) => {
                if sender.send(ReaderMessage::Line(line)).is_err() {
                    return;
                }
            }
            Err(error) => {
                let _ = sender.send(ReaderMessage::Error(error.to_string()));
                return;
            }
        }
    }
}

fn write_stdin(
    mut stdin: ChildStdin,
    requests: Receiver<Vec<u8>>,
    results: SyncSender<Result<(), String>>,
) {
    while let Ok(payload) = requests.recv() {
        let result = stdin
            .write_all(&payload)
            .and_then(|()| stdin.write_all(b"\n"))
            .and_then(|()| stdin.flush())
            .map_err(|error| error.to_string());
        let failed = result.is_err();
        if results.send(result).is_err() || failed {
            return;
        }
    }
}

fn remaining_time(deadline: Instant) -> Duration {
    deadline.saturating_duration_since(Instant::now())
}

fn read_stderr(stderr: ChildStderr, history: Arc<Mutex<VecDeque<String>>>) {
    let mut reader = BufReader::new(stderr);
    loop {
        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) => return,
            Ok(_) => {
                append_stderr_line(&history, line.trim_end().to_owned());
            }
            Err(error) => {
                append_stderr_line(&history, format!("stderr reader failed: {error}"));
                return;
            }
        }
    }
}

fn append_stderr_line(history: &Mutex<VecDeque<String>>, line: String) {
    let mut lines = history
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if lines.len() == STDERR_HISTORY_LINES {
        lines.pop_front();
    }
    lines.push_back(line);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::token::tokenize_text;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TestDirectory(PathBuf);

    impl TestDirectory {
        fn new() -> Self {
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("system clock should be after the Unix epoch")
                .as_nanos();
            let path = env::temp_dir().join(format!(
                "contrl-python-predictor-{}-{nonce}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("test directory should be created");
            Self(path)
        }

        fn write_script(&self, name: &str, source: &str) -> PathBuf {
            let path = self.0.join(name);
            fs::write(&path, source).expect("fake predictor should be written");
            path
        }
    }

    impl Drop for TestDirectory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn python_executable() -> OsString {
        env::var_os("OG_PYTHON_EXECUTABLE")
            .or_else(|| env::var_os("PYTHON"))
            .unwrap_or_else(|| OsString::from("python"))
    }

    fn fake_config(script_path: PathBuf, timeout: Duration) -> PythonPredictorConfig {
        PythonPredictorConfig {
            python_executable: python_executable(),
            script_path,
            working_directory: env::current_dir().expect("current directory should exist"),
            model_choice: "approved".into(),
            timeout,
            expected_model_version: Some(7),
        }
    }

    fn success_script() -> &'static str {
        r#"import json, sys
for line in sys.stdin:
    request = json.loads(line)
    assert request["text"] == request["context"]
    predictions = []
    for token in request["tokens"]:
        assert "start_index" in token and "start_char" in token
        prediction = {
            "token": token["original"],
            "text": token["text"],
            "original": token["original"],
            "position": token["position"],
            "label": "Action",
            "suggested_label": "Action",
            "confidence": 0.875,
            "alternatives": [{"label": "Action", "confidence": 0.875}],
            "token_info": token,
            "status": "success"
        }
        predictions.append(prediction)
    response = {
        "request_id": request["request_id"],
        "model_version": 7,
        "status": "success",
        "predictions": predictions,
        "results": predictions,
        "errors": []
    }
    print(json.dumps(response), flush=True)
"#
    }

    fn request_tokens() -> Vec<Token> {
        tokenize_text("Open Chrome 猫")
    }

    #[test]
    fn persistent_process_preserves_token_order_confidence_and_unicode() {
        let directory = TestDirectory::new();
        let script = directory.write_script("predict.py", success_script());
        let predictor = PythonPredictor::new(fake_config(script, Duration::from_secs(10)));
        let tokens = request_tokens();

        let first = predictor
            .predict_tokens(&tokens, "Open Chrome 猫")
            .expect("first prediction should succeed");
        let second = predictor
            .predict_tokens(&tokens[..1], "Open")
            .expect("second prediction should succeed");

        assert!(first.request_id.as_deref().unwrap().starts_with("rust-"));
        assert_eq!(first.predictions.len(), tokens.len());
        assert_eq!(first.predictions[2].token.as_deref(), Some("猫"));
        assert_eq!(first.predictions[1].position, Some(tokens[1].position));
        assert_eq!(first.predictions[0].confidence, Some(0.875));
        assert_eq!(second.predictions.len(), 1);
        let metrics = predictor.metrics();
        assert_eq!(metrics.requests, 2);
        assert_eq!(metrics.process_starts, 1);
        assert_eq!(metrics.process_restarts, 0);
        assert!(predictor.process_id().is_some());
    }

    #[test]
    fn submits_typed_feedback_over_the_persistent_python_channel() {
        let directory = TestDirectory::new();
        let script = directory.write_script(
            "feedback.py",
            r#"import json, sys
for line in sys.stdin:
    request = json.loads(line)
    assert request["action"] == "submit_feedback"
    assert request["token"] == "Chrome"
    assert request["predicted_label"] == "Browser"
    assert request["corrected_label"] == "Application"
    response = {
        "request_id": request["request_id"],
        "model_version": request["model_version"],
        "status": "success",
        "feedback_id": "fb-test",
        "feedback_status": "pending",
        "duplicate": False,
        "conflict": False,
        "training_eligible": False,
        "errors": []
    }
    print(json.dumps(response), flush=True)
"#,
        );
        let predictor = PythonPredictor::new(fake_config(script, Duration::from_secs(10)));
        let response = predictor
            .submit_feedback(PredictionFeedback {
                token: "Chrome".into(),
                corrected_token: None,
                context: "Open Chrome".into(),
                predicted_label: TokenLabel::Browser,
                corrected_label: Some(TokenLabel::Application),
                confidence: 0.78,
                model_version: 7,
                is_correct: false,
                label_definition: None,
            })
            .expect("feedback should be sent and acknowledged");

        assert_eq!(response.feedback_id.as_deref(), Some("fb-test"));
        assert_eq!(response.feedback_status.as_deref(), Some("pending"));
        assert!(!response.training_eligible);
        assert_eq!(predictor.metrics().requests, 1);
        assert_eq!(predictor.metrics().process_starts, 1);
    }

    #[test]
    fn rejects_invalid_feedback_before_starting_python() {
        let directory = TestDirectory::new();
        let script = directory.write_script("predict.py", success_script());
        let predictor = PythonPredictor::new(fake_config(script, Duration::from_secs(10)));

        let error = predictor
            .submit_feedback(PredictionFeedback {
                token: " ".into(),
                corrected_token: None,
                context: String::new(),
                predicted_label: TokenLabel::Browser,
                corrected_label: Some(TokenLabel::Application),
                confidence: 0.78,
                model_version: 7,
                is_correct: false,
                label_definition: None,
            })
            .expect_err("empty feedback token must be rejected");

        assert_eq!(error.code, "invalid_feedback");
        assert_eq!(predictor.metrics().process_starts, 0);
    }

    #[test]
    fn python_crash_is_reported_and_the_next_request_restarts_service() {
        let directory = TestDirectory::new();
        let counter_path = directory.0.join("starts.txt");
        let counter_literal =
            serde_json::to_string(counter_path.to_str().expect("path should be Unicode"))
                .expect("counter path should be encoded");
        let script_source = format!(
            r#"import json, os, sys
counter = {counter_literal}
if not os.path.exists(counter):
    open(counter, "w", encoding="utf-8").write("started")
    sys.exit(7)
{success}
"#,
            success = success_script()
        );
        let script = directory.write_script("crash_once.py", &script_source);
        let predictor = PythonPredictor::new(fake_config(script, Duration::from_secs(10)));
        let tokens = request_tokens();

        let error = predictor
            .predict_tokens(&tokens[..1], "Open")
            .expect_err("first process should exit before responding");
        assert_eq!(error.code, "python_process_exited");

        predictor
            .predict_tokens(&tokens[..1], "Open")
            .expect("next request should restart and succeed");
        assert_eq!(predictor.metrics().process_starts, 2);
        assert_eq!(predictor.metrics().process_restarts, 1);
    }

    #[test]
    fn timeout_stops_process_instead_of_blocking_forever() {
        let directory = TestDirectory::new();
        let script = directory.write_script("slow.py", "import sys, time\ntime.sleep(2)\n");
        let predictor = PythonPredictor::new(fake_config(script, Duration::from_millis(50)));
        let started = Instant::now();

        let error = predictor
            .predict_tokens(&request_tokens()[..1], "Open")
            .expect_err("slow service should time out");

        assert_eq!(error.code, "prediction_timeout");
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(predictor.process_id().is_none());
    }

    #[test]
    fn rejects_malformed_responses_and_unknown_labels() {
        let directory = TestDirectory::new();
        let malformed = directory.write_script("malformed.py", "print('not-json', flush=True)\n");
        let predictor = PythonPredictor::new(fake_config(malformed, Duration::from_secs(10)));
        let error = predictor
            .predict_tokens(&request_tokens()[..1], "Open")
            .expect_err("malformed JSON must be rejected");
        assert_eq!(error.code, "invalid_python_response");
        assert!(predictor.process_id().is_none());

        let unknown_label_script =
            success_script().replace("\"Action\"", "\"NotARegisteredLabel\"");
        let script = directory.write_script("unknown_label.py", &unknown_label_script);
        let predictor = PythonPredictor::new(fake_config(script, Duration::from_secs(10)));
        let error = predictor
            .predict_tokens(&request_tokens()[..1], "Open")
            .expect_err("unsupported labels must be rejected");
        assert_eq!(error.code, "invalid_python_response");
    }

    #[test]
    fn accepts_unknown_but_rejects_mismatched_or_invalid_prediction_fields() {
        let directory = TestDirectory::new();
        let unknown_script =
            success_script().replace("\"label\": \"Action\"", "\"label\": \"Unknown\"");
        let script = directory.write_script("unknown.py", &unknown_script);
        let predictor = PythonPredictor::new(fake_config(script, Duration::from_secs(10)));
        let response = predictor
            .predict_tokens(&request_tokens()[..1], "Open")
            .expect("Unknown is a valid classification outcome");
        assert_eq!(response.predictions[0].label, Some(TokenLabel::Unknown));

        let invalid_responses = [
            (
                "wrong_request_id",
                "\"request_id\": request[\"request_id\"]",
                "\"request_id\": \"wrong-id\"",
                "request_id_mismatch",
            ),
            (
                "wrong_model_version",
                "\"model_version\": 7",
                "\"model_version\": 8",
                "model_version_mismatch",
            ),
            (
                "wrong_token",
                "\"token\": token[\"original\"]",
                "\"token\": \"wrong-token\"",
                "token_mismatch",
            ),
            (
                "bad_confidence",
                "\"confidence\": 0.875",
                "\"confidence\": 1.25",
                "invalid_confidence",
            ),
        ];
        for (name, old, new, expected_code) in invalid_responses {
            let source = success_script().replace(old, new);
            let script = directory.write_script(&format!("{name}.py"), &source);
            let predictor = PythonPredictor::new(fake_config(script, Duration::from_secs(10)));
            let error = predictor
                .predict_tokens(&request_tokens()[..1], "Open")
                .expect_err("malformed prediction fields must be rejected");
            assert_eq!(error.code, expected_code, "{name}: {error:?}");
            assert!(predictor.process_id().is_none(), "{name}");
        }
    }

    #[test]
    fn missing_python_executable_returns_a_structured_process_error() {
        let directory = TestDirectory::new();
        let script = directory.write_script("predict.py", success_script());
        let mut config = fake_config(script, Duration::from_secs(1));
        config.python_executable = directory.0.join("missing-python.exe").into_os_string();
        let predictor = PythonPredictor::new(config);

        let error = predictor
            .predict_tokens(&request_tokens()[..1], "Open")
            .expect_err("missing executable should be reported");

        assert_eq!(error.code, "python_start_failed");
        assert_eq!(predictor.metrics().process_starts, 0);
    }

    #[test]
    fn model_error_response_is_returned_as_a_structured_error() {
        let directory = TestDirectory::new();
        let script = directory.write_script(
            "missing_model.py",
            r#"import json, sys
for line in sys.stdin:
    request = json.loads(line)
    response = {
        "request_id": request["request_id"],
        "model_version": None,
        "status": "error",
        "predictions": [],
        "results": [],
        "errors": [{"code": "model_unavailable", "message": "model missing"}],
        "error": {"code": "model_unavailable", "message": "model missing"}
    }
    print(json.dumps(response), flush=True)
"#,
        );
        let predictor = PythonPredictor::new(fake_config(script, Duration::from_secs(10)));

        let error = predictor
            .predict_tokens(&request_tokens()[..1], "Open")
            .expect_err("missing model should be reported");

        assert_eq!(error.code, "model_unavailable");
        assert_eq!(error.message, "model missing");
        assert!(predictor.process_id().is_some());
    }

    #[test]
    #[ignore = "manual timing probe for the configured Python model"]
    fn reports_python_model_startup_single_and_batch_latency() {
        let config = PythonPredictorConfig::from_environment()
            .expect("configured Python model should be available for a timing probe");
        let predictor = PythonPredictor::new(config);
        let tokens = tokenize_text("Open Chrome and visit github.com");

        let cold_started = Instant::now();
        predictor
            .predict_tokens(&tokens[..1], "Open")
            .expect("cold single-token prediction should succeed");
        let cold_request = cold_started.elapsed();
        let startup = predictor
            .metrics()
            .last_startup_duration
            .expect("initial process start should be measured");

        let single_started = Instant::now();
        predictor
            .predict_tokens(&tokens[..1], "Open")
            .expect("warm single-token prediction should succeed");
        let single_request = single_started.elapsed();

        let batch_started = Instant::now();
        predictor
            .predict_tokens(&tokens, "Open Chrome and visit github.com")
            .expect("batch prediction should succeed");
        let batch_request = batch_started.elapsed();

        println!(
            "PREDICTION_METRICS {{\"python_pid\":{},\"process_start_ms\":{},\"cold_single_request_ms\":{},\"warm_single_request_ms\":{},\"batch_tokens\":{},\"batch_request_ms\":{},\"process_restarts\":{}}}",
            predictor.process_id().unwrap_or_default(),
            startup.as_secs_f64() * 1000.0,
            cold_request.as_secs_f64() * 1000.0,
            single_request.as_secs_f64() * 1000.0,
            tokens.len(),
            batch_request.as_secs_f64() * 1000.0,
            predictor.metrics().process_restarts,
        );
        if let Ok(hold_ms) = env::var("OG_PREDICTION_PERF_HOLD_MS")
            && let Ok(hold_ms) = hold_ms.parse::<u64>()
        {
            thread::sleep(Duration::from_millis(hold_ms));
        }
    }
}
