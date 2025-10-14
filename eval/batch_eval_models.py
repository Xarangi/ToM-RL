import os
import subprocess
import time
import argparse
import glob
import sys
import requests
import time

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))

def wait_for_server_ready(port, timeout=800):
    """Waits for the vLLM server to be ready."""
    start_time = time.time()
    url = f"http://localhost:{port}/health"
    while time.time() - start_time < timeout:
        try:
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                print("Server is ready.")
                return True
        except requests.exceptions.RequestException:
            # Server is not up yet, wait and try again
            time.sleep(5)
    print(f"Server failed to start within {timeout} seconds.")
    return False

# Helper to recursively find all .safetensors files and their parent directories
def find_model_dirs(root_dirs):
    model_dirs = set()
    for root_dir in root_dirs:
        for dirpath, dirnames, filenames in os.walk(root_dir):
            for filename in filenames:
                if filename.endswith('.safetensors'):
                    model_dirs.add(dirpath)
    return sorted(model_dirs)

# Helper to run a command in the background
def start_vllm_server(model_dir, port, served_model_name):
    cmd = [
        "vllm",
        "serve",
        model_dir,
        "--port", str(port),
        "--served_model_name", served_model_name,
        "--data_parallel_size", "4",
    ]
    print(f"Starting vllm server: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return proc

# Helper to run all eval scripts in the eval dir
def run_eval_scripts(eval_dir, model_name):
    eval_scripts = [f for f in os.listdir(eval_dir) if f.startswith('evaluate') and f.endswith('.py') and f != os.path.basename(__file__)]
    for script in eval_scripts:
        script_path = os.path.join(eval_dir, script)
        cmd = [sys.executable, script_path,
               '--method', 'reason',
               '--parallel_execution',
               '--model_type', 'local',
               '--model', model_name]
        print(f"Running eval script: {' '.join(cmd)}")
        subprocess.run(cmd, check=False)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Batch evaluate all models in directories using vllm and eval scripts.")
    parser.add_argument('dirs', nargs='+', help='Directories to search for .safetensors models')
    parser.add_argument('--port', type=int, default=8000, help='Port to use for vllm serve')
    args = parser.parse_args()

    model_dirs = find_model_dirs(args.dirs)
    print(f"Found {len(model_dirs)} model directories:")
    for d in model_dirs:
        print(f"  {d}")

    for model_dir in model_dirs:
        served_model_name = os.path.basename(model_dir.rstrip('/'))
        proc = start_vllm_server(model_dir, args.port, served_model_name)
        print(f"Waiting for model '{served_model_name}' to load...")
        if wait_for_server_ready(args.port):
            try:
                run_eval_scripts(EVAL_DIR, served_model_name)
            finally:
                print(f"Terminating vllm server for model '{served_model_name}'")
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
