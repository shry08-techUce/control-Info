pub const FEATURE_SIZE: usize = 4096;

fn hash_feature(text: &str) -> usize {
    let mut hash: u64 = 14695981039346656037;

    for byte in text.bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(1099511628211);
    }

    (hash as usize) % FEATURE_SIZE
}

fn add_feature(
    features: &mut [f32],
    name: &str,
    weight: f32,
) {
    let index = hash_feature(name);
    features[index] += weight;
}

pub fn extract_features(
    token: &str,
    context: &str,
) -> Vec<f32> {

    let mut features = vec![0.0; FEATURE_SIZE];

    let token = token.to_lowercase();
    let context = context.to_lowercase();

    // 1. Target token feature
    add_feature(
        &mut features,
        &format!("TARGET={}", token),
        3.0,
    );

    // 2. Character n-grams
    let chars: Vec<char> = token.chars().collect();

    for n in 2..=4 {
        for window in chars.windows(n) {
            let gram: String = window.iter().collect();

            add_feature(
                &mut features,
                &format!("CHAR={}", gram),
                0.5,
            );
        }
    }

    // 3. Context word features
    let words: Vec<&str> = context.split_whitespace().collect();

    for word in &words {
        add_feature(
            &mut features,
            &format!("CONTEXT={}", word),
            1.0,
        );
    }

    // 4. Context word pairs
    for pair in words.windows(2) {
        add_feature(
            &mut features,
            &format!("PAIR={}_{}", pair[0], pair[1]),
            0.5,
        );
    }

    // 5. Context-target relationship
    add_feature(
        &mut features,
        &format!("RELATION={}_{}", token, context),
        0.5,
    );

    features
}