# Готовые артефакты

Скачайте все четыре архива из [GitHub Releases v1.0.0](https://github.com/Koomaz/context-ranker/releases/tag/v1.0.0). Общий размер около 3,29 ГБ. Для автоматической загрузки и распаковки выполните из корня репозитория в Bash

```bash
set -e
base=https://github.com/Koomaz/context-ranker/releases/download/v1.0.0
mkdir -p artifacts/published
for name in ensemble qwen-adapters roberta-qa roberta-rank; do
    curl -fL --retry 3 "$base/$name.zip" -o "artifacts/$name.zip"
    python -m zipfile -e "artifacts/$name.zip" artifacts/published
done
```

При ручной загрузке распакуйте архивы в одну папку без дополнительных каталогов с именами архивов. В `ensemble.zip` находятся обе метамодели и общий `manifest.json`. В `qwen-adapters.zip` лежат адаптеры Qwen. Архивы `roberta-qa.zip` и `roberta-rank.zip` содержат веса, конфигурации и токенизаторы ruRoBERTa.

Разместите файлы так, чтобы путь к `manifest.json` был `artifacts/published/manifest.json`. Сохраните все вложенные каталоги.

```text
artifacts/published/
├── manifest.json
├── qwen4b/
│   ├── adapter_config.json
│   └── adapter_model.safetensors
├── qwen8b/
│   ├── adapter_config.json
│   └── adapter_model.safetensors
├── roberta-qa/
│   ├── model.safetensors
│   ├── checkpoint.json
│   ├── model/
│   └── tokenizer/
├── roberta-rank/
│   ├── model.safetensors
│   ├── checkpoint.json
│   ├── model/
│   └── tokenizer/
└── ensemble/
    ├── candidate-stack.joblib
    └── both-guard.joblib
```

В режиме `infer` код проверяет размеры и SHA-256 из манифеста. Базовые модели скачиваются с публичных страниц Hugging Face по своим ревизиям. Оригинальные данные берутся у организаторов.
