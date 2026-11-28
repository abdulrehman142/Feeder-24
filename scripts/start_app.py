"""Start the API on port 8000 and the Vite UI on port 5173."""
from pathlib import Path
import argparse
import json
import os
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / 'frontend'
PYTHON = ROOT / '.venv/bin/python'
API_URL = 'http://127.0.0.1:8000'
FRONTEND_URL = 'http://127.0.0.1:5173'


def fetch(url):
    try:
        with urllib.request.urlopen(url, timeout=1) as response:
            return response.status, response.read()
    except (urllib.error.URLError, TimeoutError):
        return None


def port_is_open(port):
    try:
        with socket.create_connection(('127.0.0.1', port), timeout=.5):
            return True
    except OSError:
        return False


def backend_is_ready():
    health = fetch(API_URL + '/api/health')
    root = fetch(API_URL + '/')
    if health is None or root is None:
        return False
    try:
        health_data = json.loads(health[1])
        root_data = json.loads(root[1])
    except json.JSONDecodeError:
        return False
    return health_data.get('application') == 'FEEDER' and root_data.get('service') == 'FEEDER API'


def frontend_is_ready():
    response = fetch(FRONTEND_URL)
    return response is not None and b'@vite/client' in response[1]


def start_backend():
    return subprocess.Popen(
        [
            str(PYTHON),
            '-m',
            'uvicorn',
            'backend.main:app',
            '--host',
            '127.0.0.1',
            '--port',
            '8000',
            '--log-level',
            'info',
        ],
        cwd=ROOT,
        env=os.environ.copy(),
    )


def wait_for_backend(process):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError('The FEEDER API exited while starting.')
        if backend_is_ready():
            return
        time.sleep(.25)
    raise RuntimeError('The FEEDER API did not become ready on 127.0.0.1:8000.')


def stop_process(process):
    if process is not None and process.poll() is None:
        process.terminate()
        process.wait()


def ensure_frontend():
    if frontend_is_ready():
        return None
    if port_is_open(5173):
        raise RuntimeError('Port 5173 is occupied by a service other than this Vite frontend.')
    if not (FRONTEND / 'node_modules').exists():
        subprocess.run(
            ['npm', 'ci', '--cache', str(FRONTEND / '.npm-cache')],
            cwd=FRONTEND,
            check=True,
        )
    (ROOT / 'logs').mkdir(exist_ok=True)
    stream = (ROOT / 'logs/frontend_dev_server.log').open('a')
    process = subprocess.Popen(
        ['npm', 'run', 'dev', '--', '--host', '127.0.0.1', '--port', '5173', '--strictPort'],
        cwd=FRONTEND,
        stdout=stream,
        stderr=subprocess.STDOUT,
        env=os.environ.copy(),
    )
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError('Vite exited while starting; see logs/frontend_dev_server.log.')
        if frontend_is_ready():
            return process
        time.sleep(.25)
    process.terminate()
    process.wait()
    raise RuntimeError('Vite did not become ready on 127.0.0.1:5173.')


def start_mlflow():
    if fetch('http://127.0.0.1:5001/health') is not None:
        return
    (ROOT / 'logs').mkdir(exist_ok=True)
    stream = (ROOT / 'logs/mlflow_server.log').open('a')
    subprocess.Popen(
        [
            str(PYTHON),
            '-m',
            'mlflow',
            'server',
            '--backend-store-uri',
            'sqlite:///' + str(ROOT / 'mlflow.db'),
            '--host',
            '127.0.0.1',
            '--port',
            '5001',
            '--workers',
            '1',
        ],
        cwd=ROOT,
        stdout=stream,
        stderr=subprocess.STDOUT,
        env={**os.environ, 'MLFLOW_DISABLE_AGENT_HINT': '1'},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    backend_ready = backend_is_ready()
    if not backend_ready and port_is_open(8000):
        raise RuntimeError('Port 8000 is occupied by a service other than the FEEDER API.')
    if not (ROOT / 'data/feeders.csv').exists():
        subprocess.run([str(PYTHON), 'scripts/restore_data.py'], cwd=ROOT, check=True)
    if not (ROOT / 'outputs/reference/submission_b.csv').exists():
        subprocess.run([str(PYTHON), 'scripts/restore_champion.py'], cwd=ROOT, check=True)
    if not (ROOT / 'mlflow.db').exists() and (ROOT / 'releases/final_submission/results.json').exists():
        subprocess.run([str(PYTHON), 'scripts/import_tracking.py'], cwd=ROOT, check=True)

    start_mlflow()
    frontend_process = ensure_frontend()
    if args.open:
        threading.Timer(2, lambda: webbrowser.open(FRONTEND_URL)).start()

    print('FEEDER frontend:', FRONTEND_URL, flush=True)
    print('FEEDER API:', API_URL, flush=True)
    if backend_ready:
        print('The API is already running.', flush=True)
        if frontend_process is None:
            return
        try:
            frontend_process.wait()
        except KeyboardInterrupt:
            stop_process(frontend_process)
        return

    backend_process = start_backend()
    try:
        wait_for_backend(backend_process)
        if args.open:
            webbrowser.open(FRONTEND_URL)
        backend_process.wait()
    except KeyboardInterrupt:
        stop_process(backend_process)
    finally:
        stop_process(backend_process)
        stop_process(frontend_process)


if __name__ == '__main__':
    main()
