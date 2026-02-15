use criterion::{black_box, criterion_group, criterion_main, Criterion};
use rig::completion::Prompt;
use rig::extractor::Extractor;
use rig::prelude::*;
use rig::providers::gemini;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
struct VocabularyItem {
    word: String,
    translation: String,
    example_sentence: String,
    part_of_speech: String,
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
struct GeminiResponse {
    words: Vec<VocabularyItem>,
}

fn extract_json_from_response(response: &str) -> String {
    if let Some(start) = response.find('{') {
        if let Some(end) = response.rfind('}') {
            if end > start {
                return response[start..=end].to_string();
            }
        }
    }
    response.to_string()
}

fn prompt_text(language: &str, native_lang: &str) -> String {
    format!(
        "Generate a JSON vocabulary list for {} language learners at level A1. \
         The list should contain 3 commonly used words with translations to {}. \
         Return ONLY valid JSON with this structure: \
         {{ \
           \"words\": [ \
             {{ \
               \"word\": \"<word in {}>\", \
               \"translation\": \"<translation in {}>\", \
               \"example_sentence\": \"<example sentence in {}>\", \
               \"part_of_speech\": \"<noun|verb|adjective|adverb|etc>\" \
             }} \
           ] \
         }}",
        language, native_lang, language, native_lang, language
    )
}

fn gemini_custom_bench(c: &mut Criterion) {
    if std::env::var("GEMINI_API_KEY").is_err() {
        eprintln!("Skipping real Gemini bench: GEMINI_API_KEY not set");
        return;
    }
    if std::env::var("REAL_GEMINI_BENCH").ok().as_deref() != Some("1") {
        eprintln!("Skipping real Gemini bench: set REAL_GEMINI_BENCH=1 to enable");
        return;
    }

    let rt = tokio::runtime::Runtime::new().expect("runtime");
    let _guard = rt.enter();
    let client = gemini::Client::from_env();

    let agent = client
        .agent("gemini-2.0-flash")
        .preamble(
            "You are an expert language learning assistant. Your task is to generate \
             comprehensive vocabulary lists for language learners. You provide accurate \
             translations, example sentences, and parts of speech. Always return valid JSON.",
        )
        .build();

    let prompt = prompt_text("Spanish", "English");

    c.bench_function("gemini_custom_json_extract", |b| {
        b.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                let start = Instant::now();
                let response: String = rt
                    .block_on(async { agent.prompt(black_box(prompt.as_str())).await })
                    .expect("gemini response");
                let json_str = extract_json_from_response(&response);
                let parsed: GeminiResponse =
                    serde_json::from_str(&json_str).expect("parse gemini json");
                black_box(parsed);
                total += start.elapsed();
            }
            total
        })
    });
}

fn gemini_rig_bench(c: &mut Criterion) {
    if std::env::var("GEMINI_API_KEY").is_err() {
        eprintln!("Skipping real Gemini bench: GEMINI_API_KEY not set");
        return;
    }
    if std::env::var("REAL_GEMINI_BENCH").ok().as_deref() != Some("1") {
        eprintln!("Skipping real Gemini bench: set REAL_GEMINI_BENCH=1 to enable");
        return;
    }

    let rt = tokio::runtime::Runtime::new().expect("runtime");
    let _guard = rt.enter();
    let client = gemini::Client::from_env();

    let extractor: Extractor<_, GeminiResponse> = client
        .extractor::<GeminiResponse>("gemini-2.0-flash")
        .preamble(
            "You are an expert language learning assistant. Your task is to generate \
             comprehensive vocabulary lists for language learners. You provide accurate \
             translations, example sentences, and parts of speech.",
        )
        .build();

    let prompt = prompt_text("Spanish", "English");

    c.bench_function("gemini_rig_extractor", |b| {
        b.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                let start = Instant::now();
                let parsed = rt
                    .block_on(extractor.extract(black_box(&prompt)))
                    .expect("extractor response");
                black_box(parsed);
                total += start.elapsed();
            }
            total
        })
    });
}

criterion_group!(
    name = benches;
    config = Criterion::default()
        .sample_size(10)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(5));
    targets = gemini_custom_bench, gemini_rig_bench
);
criterion_main!(benches);
