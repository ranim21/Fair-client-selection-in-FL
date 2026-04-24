import subprocess
import os

def run_clients():
    state_list = ['AL', 'AK', 'AZ', 'AR', 'CA', 'CO', 'CT', 'DE', 'FL', 'GA', 'HI',
                  'ID', 'IL', 'IN', 'IA', 'KS', 'KY', 'LA', 'ME', 'MD', 'MA', 'MI',
                  'MN', 'MS', 'MO', 'MT', 'NE', 'NV', 'NH', 'NJ', 'NM', 'NY', 'NC',
                  'ND', 'OH', 'OK', 'OR', 'PA', 'RI', 'SC', 'SD', 'TN', 'TX', 'UT',
                  'VT', 'VA', 'WA', 'WV', 'WI', 'WY', 'PR']

    processes = []

    for state in state_list:
        command = ['python3', 'clientACS.py', '-s', state]
        log_file = open(f'logs/clientACS_{state}.log', 'w')
        proc = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT)
        processes.append((proc, state, log_file))

    for proc, state, log_file in processes:
        proc.wait()
        log_file.close()
        print(f"Client {state} finished with exit code {proc.returncode}")

if __name__ == "__main__":
    # Make sure logs directory exists
    os.makedirs('logs', exist_ok=True)
    run_clients()
