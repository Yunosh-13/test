# Investor Behavior Lab

Streamlit research prototype for generative-AI investor behavior experiments: loss aversion and disposition effect using 0050 as the reference ETF.

## 1. Run the web app

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

In GitHub Codespaces, open the **Ports** tab and open port `8501`.

## 2. Modes

- **展示模式**: runs deterministic illustrative decisions so the interface and data flow can be demonstrated. These results are explicitly marked and must not be used as research evidence.
- **Ollama**: sends prompts to an Ollama `/api/chat` endpoint and parses JSON responses. The Ollama service must be reachable from the same environment running Streamlit.

For Ollama, install/start Ollama in the runtime environment, then:

```bash
ollama pull qwen2.5:0.5b
ollama serve
```

In another terminal, run Streamlit. Set the sidebar endpoint to `http://127.0.0.1:11434` and model to `qwen2.5:0.5b`.

**Codespaces note:** `127.0.0.1` means the Codespace container, not your personal computer. If Ollama runs on your own computer, the Codespace cannot reach it via that address. For the first presentation, use 展示模式; for actual model experiments, run Ollama in the Codespace or configure a secure reachable endpoint. Do not expose an unauthenticated model API publicly.

## 3. Experiments

### Loss aversion
Controlled mixed-gamble choices vary loss magnitude and compare neutral vs loss-salience framing. Acceptance rate and decision patterns are descriptive. Acceptance rate alone does not estimate the prospect-theory loss-aversion coefficient λ.

### Disposition effect
Paired hypothetical 0050 holdings compare sell intent for gain and loss positions. The displayed PGR/PLR-style opportunity rates are a controlled-scenario approximation, not a full historical brokerage-account PGR/PLR. A full historical study requires a chronological portfolio ledger, lot-level cost basis (e.g. FIFO), fees, corporate actions, and no-lookahead execution rules.

## 4. Results and reproducibility

Every run creates a unique folder under `results/` with:

- `decision_logs.csv`: trial-level records and raw model response
- `run_metadata.json`: model/backend/parameter/run metadata

The app does not overwrite earlier run folders. Results are excluded from Git by default; download or archive them separately if needed.

## 5. Research limitations

- Qwen2.5-0.5B is a pipeline-testing model; validate arithmetic, probability comprehension, and instruction following before treating outputs as evidence.
- The demo backend is not an LLM and is not research evidence.
- Repeated calls to one model are repeated model outputs, not independent human participants.
- The current prototype does not claim to estimate λ or reproduce a complete historical-account disposition-effect study.
