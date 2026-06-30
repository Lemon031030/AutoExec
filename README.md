# AutoExec

AutoExec runs shell scripts in order. It is useful for long GPU jobs such as:

1. fine-tuning a model
2. running inference
3. evaluating the output

If one script succeeds, AutoExec starts the next one. If one script fails,
AutoExec stops by default and returns that script's exit code.

## Install

The tool has no third-party Python dependencies.

```bash
chmod +x autoexec.py
```

Optional: copy it to a directory on your server's `PATH`.

```bash
cp autoexec.py ~/.local/bin/autoexec
chmod +x ~/.local/bin/autoexec
```

## Basic Usage

```bash
./autoexec.py train.sh infer.sh eval.sh
```

Each script can still be a normal standalone shell file:

```bash
eval "$(conda shell.bash hook)"
conda activate llama-factory
export CUDA_VISIBLE_DEVICES=0
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
cd projects/LLaMA-Factory/
llamafactory-cli train examples/qwen3-8B/cutoff3000/BGL_1000_450.yaml
```

AutoExec streams script output to the terminal and also writes per-script logs
to `autoexec_logs/`.

## CUDA Usage

Automatically select the GPU with the most free memory:

```bash
./autoexec.py --use-cuda train.sh infer.sh eval.sh
```

Use a specific GPU:

```bash
./autoexec.py --use-cuda --gpu 1 train.sh infer.sh eval.sh
```

When CUDA mode is enabled, AutoExec sets `CUDA_VISIBLE_DEVICES` before running
each script. By default, if a script contains a simple line like
`export CUDA_VISIBLE_DEVICES=0`, AutoExec skips that line so the selected GPU
wins.

If you want to preserve the script's original CUDA setting, use:

```bash
./autoexec.py --use-cuda --gpu 1 --keep-script-cuda train.sh infer.sh eval.sh
```

## Other Options

Disable log files:

```bash
./autoexec.py --log-dir "" train.sh infer.sh
```

Use another shell:

```bash
./autoexec.py --shell zsh train.sh infer.sh
```

Continue even if a script fails:

```bash
./autoexec.py --continue-on-error train.sh infer.sh eval.sh
```

