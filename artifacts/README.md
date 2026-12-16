# Готовые артефакты

Ссылка на пакет trained-artifacts будет добавлена владельцем после размещения файлов. В пакете находятся две LoRA и два полных обученных checkpoint ruRoBERTa, метамодели и контрольные суммы. Требуются только эти модели.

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
