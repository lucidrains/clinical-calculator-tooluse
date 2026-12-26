# /// script
# dependencies = [
#     "fire",
#     "nimporter-plus>=0.0.10",
#     "pyyaml>=6.0"
# ]
# ///

from pathlib import Path
import fire

from clinical_calculator_tooluse import (
    CLINICAL_CALCULATOR_FNS,
    CLINICAL_LABEL_ATTRS,
    AnthropicLLM,
    GeminiLLM,
    GuidelineHarness,
    HuggingFaceLLM,
    OpenAICompatibleLLM,
    load_verification_suite,
)

# provider endpoints

OPENAI_COMPAT_URLS = dict(
    ollama = 'http://localhost:11434/v1',
    openrouter = 'https://openrouter.ai/api/v1',
    deepseek = 'https://api.deepseek.com/v1',
)

OPENAI_COMPAT_PROVIDERS = {
    'openai',
    'openai_compat',
    'openrouter',
    'vllm',
    'ollama',
    'sglang',
    'deepseek',
}

def build_llm(provider: str, model: str, base_url: str = ''):
    name = provider.strip().lower()

    if name in OPENAI_COMPAT_PROVIDERS:
        url = base_url or OPENAI_COMPAT_URLS.get(name, 'https://api.openai.com/v1')
        return OpenAICompatibleLLM(model = model, base_url = url)

    if name == 'anthropic':
        return AnthropicLLM(model = model)

    if name == 'gemini':
        return GeminiLLM(model = model)

    if name in ('hf', 'huggingface'):
        return HuggingFaceLLM(model)

    raise ValueError(f'unsupported provider: {provider!r}')

def main(
    guideline: str,
    provider: str = 'openai',
    model: str = 'gpt-4o',
    base_url: str = '',
    adversary_provider: str = '',
    adversary_model: str = '',
    adversary_base_url: str = '',
    golden_suite: str = '',
    out_dir: str = 'compiled_kb',
    max_rounds: int = 5,
    n_blind_cases: int = 6,
    n_whitebox_cases: int = 3,
    require_provenance: bool = True,
):
    compiler = build_llm(provider, model, base_url = base_url)

    adversary = (
        build_llm(
            adversary_provider or provider,
            adversary_model,
            base_url = adversary_base_url or base_url,
        )
        if adversary_model else compiler
    )

    harness = GuidelineHarness(
        compiler,
        adversary_llm = adversary,
        calculators = CLINICAL_CALCULATOR_FNS,
        label_attrs = CLINICAL_LABEL_ATTRS,
    )

    guideline_text = Path(guideline).read_text(encoding = 'utf-8')
    golden_cases = load_verification_suite(golden_suite) if golden_suite else None

    result = harness.run(
        guideline_text,
        golden_cases = golden_cases,
        max_rounds = max_rounds,
        n_blind_cases = n_blind_cases,
        n_whitebox_cases = n_whitebox_cases,
        require_provenance = require_provenance,
    )

    result.save(out_dir)
    print(f'{result.report.summary()}\nSaved compiled bundle and report to {out_dir}')

if __name__ == '__main__':
    fire.Fire(main)
