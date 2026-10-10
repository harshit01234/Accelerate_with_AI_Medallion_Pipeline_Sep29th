# Medallion pipeline

## Run the dashboard

From the medallion-pipeline directory in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app\dashboard.py
```

Open http://localhost:8501 and select Run pipeline. Select Landing CSVs,
create Bronze, review and approve Bronze, then review Silver and the Gold
configuration before approving Gold. Each file has its own run ID and audit log.

## Groq Supervisor

Enter credentials directly in the local .env file, never in chat or source control:

```dotenv
LLM_PROVIDER=groq
GROQ_API_KEY=your-key-here
GROQ_MODEL=openai/gpt-oss-20b
```

Restart Streamlit after modifying configuration or imported agent modules.
Choose Groq Supervisor on Run pipeline. This mode explicitly uses Groq regardless
of other provider settings. Deterministic mode remains available without a key.

The LangChain agent inspects schema metadata and invokes a fixed transformation
tool for each phase. Transformations and data stay local; column names, types,
row counts, task settings, and tool results are sent to Groq. Provider requests
may incur costs and are subject to the account's limits and model availability.

The model cannot change approved rules, run generated code, bypass approval,
or access arbitrary files. Local checks verify the result before the orchestrator
writes a layer. A missing verified result or provider failure stops that phase
instead of silently switching to deterministic mode. API requests have timeouts
and bounded retries; the agent loop is bounded, and Groq batches use two workers.

Agent traces are under data/traces and visible in Traces. Stage and approval
events are in audit_logs and visible in Audit. The trace plan is a concise task
goal, not hidden model reasoning. Current approvals use session state rather
than durable checkpoints, and batch failures do not automatically roll back
successful files. Gold mappings remain per-file; cross-file joins and automatic
natural-language-to-mapping generation are not implemented.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_supervisor.py tests/test_pipeline.py tests/test_observability.py tests/test_audit.py -q
```

Supervisor tests use fake agents and never call Groq or require a real API key.