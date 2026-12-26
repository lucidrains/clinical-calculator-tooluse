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
    AnthropicLLM,
    GeminiLLM,
    GuidelineHarness,
    HuggingFaceLLM,
    OpenAICompatibleLLM,
    load_verification_suite,
)
from clinical_calculator_tooluse.expert_calculators import CLINICAL_LABEL_ATTRS

def build_llm(provider: str, model: str, base_url: str = ''):
    p = provider.strip().lower()
    if p in ('openai', 'openai_compat', 'openrouter', 'vllm', 'ollama', 'sglang', 'deepseek'):
        url = base_url or (
            'http://localhost:11434/v1' if p == 'ollama' else
            'https://openrouter.ai/api/v1' if p == 'openrouter' else
            'https://api.deepseek.com/v1' if p == 'deepseek' else
            'https://api.openai.com/v1'
        )
        return OpenAICompatibleLLM(model = model, base_url = url)
    if p == 'anthropic':
        return AnthropicLLM(model = model)
    if p == 'gemini':
        return GeminiLLM(model = model)
    if p in ('hf', 'huggingface'):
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
    guideline_text = Path(guideline).read_text(encoding = 'utf-8')
    compiler = build_llm(provider, model, base_url = base_url)
    adversary = (
        build_llm(adversary_provider or provider, adversary_model, base_url = adversary_base_url or base_url)
        if adversary_model else compiler
    )
    golden = load_verification_suite(golden_suite) if golden_suite else None

    harness = GuidelineHarness(
        compiler,
        adversary_llm = adversary,
        calculators = CLINICAL_CALCULATOR_FNS,
        label_attrs = CLINICAL_LABEL_ATTRS,
    )
    res = harness.run(
        guideline_text,
        golden_cases = golden,
        max_rounds = max_rounds,
        n_blind_cases = n_blind_cases,
        n_whitebox_cases = n_whitebox_cases,
        require_provenance = require_provenance,
    )
    res.save(out_dir)
    print(res.report.summary())
    print(f'Saved compiled bundle and report to {out_dir}')

if __name__ == '__main__':
    fire.Fire(main)
