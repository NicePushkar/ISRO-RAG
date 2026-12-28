# Image to Markdown with Ollama

This tool sends each supported image directly to the locally running Ollama
vision model `gemma4:e2b` and saves the extracted document as Markdown. It
processes images sequentially and uses no OCR framework or extra Python package.

## Project structure

```text
vlm_response/
├── test_images/     # Place .jpg, .jpeg, .png, or .webp files here
├── output/          # One .md file per image, created automatically
├── main.py          # Discovery, sequential processing, and CLI
├── vlm_engine.py    # Local Ollama vision request
└── README.md
```

## Start Ollama and load the model

Open a terminal and start the local Ollama service if it is not already
running:

```powershell
ollama serve
```

In another terminal, confirm the model is installed (pull it only if needed),
then load it once:

```powershell
ollama list
ollama pull gemma4:e2b
```

The script loads the model automatically when needed and asks Ollama to keep
it loaded for 10 minutes after each request.

## Run

From this folder, using the existing project virtual environment:

```powershell
..\.venv\Scripts\python.exe main.py
```

Or activate the environment first and use the requested commands:

```powershell
..\.venv\Scripts\Activate.ps1
python main.py
python main.py --force
```

Each image is sent to `gemma4:e2b` and saved as
`output/<same-base-name>.md`. Existing outputs are skipped; `--force` replaces
them. One failed image does not stop the remaining files; the process exits
with a nonzero status if any image failed.

## Configuration and troubleshooting

The model name, local API URL, and request timeout are constants near the top
of `vlm_engine.py`. Increase the 600 second timeout if CPU inference for a
large image takes longer.

- **Connection refused:** make sure Ollama is running (`ollama serve`) and
  available at `localhost:11434`.
- **Model not found:** check `ollama list` and run `ollama pull gemma4:e2b`.
- **Timeout:** first inference can be slow on CPU; allow the request to finish
  or increase `TIMEOUT_SECONDS`.
- **Unclear text:** the model marks unreadable areas `[Illegible]`; verify the
  source image is legible and oriented correctly. Results can vary with image
  quality and model vision capabilities.
