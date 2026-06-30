#!/usr/bin/env python3
"""Run shell scripts sequentially, optionally pinning them to a CUDA GPU."""

from __future__ import annotations

import argparse
import datetime as _dt
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable


CUDA_EXPORT_RE = re.compile(r"^\s*(?:export\s+)?CUDA_VISIBLE_DEVICES\s*=")


class AutoExecError(RuntimeError):
    """Raised for user-facing execution errors."""


def timestamp() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    print(f"[{timestamp()}] {message}", flush=True)


def run_command(command: list[str]) -> str:
    try:
        completed = subprocess.run(
            command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except FileNotFoundError as exc:
        raise AutoExecError(f"Command not found: {command[0]}") from exc
    except subprocess.CalledProcessError as exc:
        details = (exc.stderr or exc.stdout or "").strip()
        suffix = f"\n{details}" if details else ""
        raise AutoExecError(
            f"Command failed with exit code {exc.returncode}: {shlex.join(command)}{suffix}"
        ) from exc
    return completed.stdout


def parse_nvidia_smi_csv(output: str) -> list[dict[str, int | str]]:
    gpus: list[dict[str, int | str]] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 4:
            continue

        try:
            index = int(fields[0])
            free_mb = int(fields[2])
            total_mb = int(fields[3])
        except ValueError:
            continue

        gpus.append(
            {
                "index": index,
                "name": fields[1],
                "free_mb": free_mb,
                "total_mb": total_mb,
            }
        )
    return gpus


def query_gpus() -> list[dict[str, int | str]]:
    output = run_command(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    gpus = parse_nvidia_smi_csv(output)
    if not gpus:
        raise AutoExecError("nvidia-smi did not return any GPU information.")
    return gpus


def choose_gpu(gpu_arg: str | None) -> str:
    if gpu_arg:
        return gpu_arg

    gpus = query_gpus()
    selected = max(gpus, key=lambda gpu: int(gpu["free_mb"]))
    log(
        "Selected GPU "
        f"{selected['index']} ({selected['name']}), "
        f"free memory {selected['free_mb']} MiB / {selected['total_mb']} MiB."
    )
    return str(selected["index"])


def require_scripts(paths: Iterable[str]) -> list[Path]:
    scripts: list[Path] = []
    for raw_path in paths:
        path = Path(raw_path).expanduser()
        if not path.exists():
            raise AutoExecError(f"Script does not exist: {path}")
        if not path.is_file():
            raise AutoExecError(f"Script is not a file: {path}")
        scripts.append(path.resolve())
    return scripts


def script_shell(script: Path, requested_shell: str | None) -> list[str]:
    if requested_shell:
        return shlex.split(requested_shell)

    with script.open("r", encoding="utf-8") as handle:
        first_line = handle.readline().strip()
    if first_line.startswith("#!"):
        return shlex.split(first_line[2:].strip())
    return ["bash"]


def create_wrapper(script: Path, cuda_device: str | None, keep_script_cuda: bool) -> Path:
    temp_dir = Path(tempfile.mkdtemp(prefix="autoexec-"))
    wrapper = temp_dir / f"{script.stem}.autoexec.sh"

    source = script.read_text(encoding="utf-8")
    source_lines = source.splitlines()
    if source.endswith("\n"):
        source_lines.append("")

    with wrapper.open("w", encoding="utf-8") as handle:
        handle.write("#!/usr/bin/env bash\n")
        if cuda_device is not None:
            handle.write(f"export CUDA_VISIBLE_DEVICES={shlex.quote(cuda_device)}\n")
        handle.write(f"# autoexec wrapper for: {script}\n")

        for line in source_lines:
            if (
                cuda_device is not None
                and not keep_script_cuda
                and CUDA_EXPORT_RE.match(line)
            ):
                handle.write(f"# autoexec skipped original CUDA setting: {line}\n")
                continue
            handle.write(f"{line}\n")

    wrapper.chmod(0o700)
    return wrapper


def stream_process(
    command: list[str],
    env: dict[str, str],
    log_file: Path | None,
    cwd: Path,
) -> int:
    log_handle = None
    process = None

    def forward_signal(signum: int, _frame: object) -> None:
        if process and process.poll() is None:
            log(f"Received signal {signum}; forwarding to child process.")
            process.send_signal(signum)

    previous_sigint = signal.getsignal(signal.SIGINT)
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, forward_signal)
    signal.signal(signal.SIGTERM, forward_signal)

    try:
        if log_file:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            log_handle = log_file.open("a", encoding="utf-8")
            log_handle.write(f"\n===== autoexec command started at {timestamp()} =====\n")
            log_handle.write(f"$ {shlex.join(command)}\n\n")
            log_handle.flush()

        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        assert process.stdout is not None
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                if log_handle:
                    log_handle.write(line)
                    log_handle.flush()
        finally:
            process.stdout.close()

        return process.wait()
    finally:
        signal.signal(signal.SIGINT, previous_sigint)
        signal.signal(signal.SIGTERM, previous_sigterm)
        if log_handle:
            log_handle.write(f"\n===== autoexec command finished at {timestamp()} =====\n")
            log_handle.close()


def run_scripts(args: argparse.Namespace) -> int:
    scripts = require_scripts(args.scripts)
    cuda_device = choose_gpu(args.gpu) if args.use_cuda else None

    if cuda_device is not None:
        log(f"CUDA mode enabled; using CUDA_VISIBLE_DEVICES={cuda_device}.")

    env = os.environ.copy()
    if cuda_device is not None:
        env["CUDA_VISIBLE_DEVICES"] = cuda_device

    for index, script in enumerate(scripts, start=1):
        wrapper = create_wrapper(script, cuda_device, args.keep_script_cuda)
        shell = script_shell(script, args.shell)
        command = [*shell, str(wrapper)]
        log_path = None
        if args.log_dir:
            log_name = f"{index:02d}-{script.stem}-{_dt.datetime.now().strftime('%Y%m%d-%H%M%S')}.log"
            log_path = Path(args.log_dir).expanduser().resolve() / log_name

        log(f"Starting script {index}/{len(scripts)}: {script}")
        if log_path:
            log(f"Writing combined stdout/stderr to: {log_path}")

        try:
            exit_code = stream_process(command, env=env, log_file=log_path, cwd=Path.cwd())
        finally:
            shutil.rmtree(wrapper.parent, ignore_errors=True)
        if exit_code == 0:
            log(f"Finished script {index}/{len(scripts)} successfully: {script}")
            continue

        log(f"Script failed with exit code {exit_code}: {script}")
        if args.continue_on_error:
            log("Continuing because --continue-on-error was provided.")
            continue
        return exit_code

    log("All scripts finished.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="autoexec",
        description="Run shell scripts one after another and optionally bind them to a CUDA GPU.",
    )
    parser.add_argument(
        "scripts",
        nargs="+",
        help="Shell script files to run in order.",
    )
    parser.add_argument(
        "--use-cuda",
        action="store_true",
        help="Enable CUDA GPU selection and set CUDA_VISIBLE_DEVICES for every script.",
    )
    parser.add_argument(
        "--gpu",
        help=(
            "GPU id to use, for example 0. If omitted with --use-cuda, autoexec selects "
            "the GPU with the most free memory using nvidia-smi."
        ),
    )
    parser.add_argument(
        "--keep-script-cuda",
        action="store_true",
        help=(
            "Keep CUDA_VISIBLE_DEVICES assignments already present in scripts. By default, "
            "autoexec skips common CUDA_VISIBLE_DEVICES=... lines so the selected GPU wins."
        ),
    )
    parser.add_argument(
        "--shell",
        help="Shell executable used to run scripts. Defaults to the script shebang or bash.",
    )
    parser.add_argument(
        "--log-dir",
        default="autoexec_logs",
        help="Directory for per-script combined stdout/stderr logs. Use an empty value to disable.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue with later scripts even if a script exits with a non-zero status.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.gpu and not args.use_cuda:
        parser.error("--gpu requires --use-cuda")
    if args.log_dir == "":
        args.log_dir = None

    if args.use_cuda and shutil.which("nvidia-smi") is None and not args.gpu:
        raise AutoExecError(
            "--use-cuda without --gpu requires nvidia-smi, but nvidia-smi was not found."
        )

    try:
        return run_scripts(args)
    except AutoExecError as exc:
        print(f"autoexec: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
