use criterion::{black_box, criterion_group, criterion_main, Criterion};
use rig::completion::message::{AssistantContent, ToolCall, ToolFunction};
use rig::completion::{
    CompletionError, CompletionModel, CompletionRequest, CompletionResponse, Usage,
};
use rig::extractor::ExtractorBuilder;
use rig::streaming::StreamingCompletionResponse;
use rig::OneOrMany;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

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

fn sample_json_value() -> serde_json::Value {
    serde_json::json!({
        "words": [
            {
                "word": "hola",
                "translation": "hello",
                "example_sentence": "Hola, ¿cómo estás?",
                "part_of_speech": "interjection"
            },
            {
                "word": "libro",
                "translation": "book",
                "example_sentence": "El libro está en la mesa.",
                "part_of_speech": "noun"
            },
            {
                "word": "rápido",
                "translation": "fast",
                "example_sentence": "El coche es rápido.",
                "part_of_speech": "adjective"
            }
        ]
    })
}

fn sample_response_text() -> String {
    let json_str = serde_json::to_string(&sample_json_value()).expect("sample json");
    format!("Here is your data:\n{}\nThanks!", json_str)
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

#[derive(Clone)]
struct DummyClient {
    submit_args: serde_json::Value,
}

#[derive(Clone)]
struct DummyModel {
    submit_args: serde_json::Value,
}

impl CompletionModel for DummyModel {
    type Response = ();
    type StreamingResponse = ();
    type Client = DummyClient;

    fn make(client: &Self::Client, _model: impl Into<String>) -> Self {
        Self {
            submit_args: client.submit_args.clone(),
        }
    }

    fn completion(
        &self,
        _request: CompletionRequest,
    ) -> impl std::future::Future<Output = Result<CompletionResponse<Self::Response>, CompletionError>>
           + rig::wasm_compat::WasmCompatSend {
        let submit = ToolCall::new(
            "submit-1".to_string(),
            ToolFunction::new("submit".to_string(), self.submit_args.clone()),
        );

        async move {
            Ok(CompletionResponse {
                choice: OneOrMany::one(AssistantContent::ToolCall(submit)),
                usage: Usage::new(),
                raw_response: (),
            })
        }
    }

    fn stream(
        &self,
        _request: CompletionRequest,
    ) -> impl std::future::Future<
        Output = Result<StreamingCompletionResponse<Self::StreamingResponse>, CompletionError>,
    > + rig::wasm_compat::WasmCompatSend {
        async {
            Err(CompletionError::ProviderError(
                "streaming not supported".to_string(),
            ))
        }
    }
}

fn bench_custom_extractor(c: &mut Criterion) {
    let response_text = sample_response_text();

    c.bench_function("custom_json_extract_and_parse", |b| {
        b.iter(|| {
            let json_str = extract_json_from_response(black_box(&response_text));
            let parsed: GeminiResponse = serde_json::from_str(&json_str).expect("parse");
            black_box(parsed);
        })
    });
}

fn bench_rig_extractor(c: &mut Criterion) {
    let submit_args = sample_json_value();
    let client = DummyClient { submit_args };
    let model = DummyModel::make(&client, "dummy");
    let rt = tokio::runtime::Runtime::new().expect("runtime");
    let _guard = rt.enter();
    let extractor = ExtractorBuilder::<_, GeminiResponse>::new(model).build();

    c.bench_function("rig_extractor_tool_call", |b| {
        b.iter(|| {
            let parsed = rt
                .block_on(extractor.extract(black_box("prompt")))
                .expect("extract");
            black_box(parsed);
        })
    });
}

criterion_group!(benches, bench_custom_extractor, bench_rig_extractor);
criterion_main!(benches);
