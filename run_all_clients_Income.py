import subprocess
import os

def run_clients():
    # Initialize the range for client IDs correctly
    client_list = range(1, 101)

    processes = []

    # Ensure the logs directory exists
    os.makedirs('logs', exist_ok=True)

    # Use the correct syntax for iterating over client IDs
    for client in client_list:
        command = ['python3', 'IncomeACS.py', '-c', str(client)]
        log_file_path = f'logs/IncomeACS_{client}.log'
        try:
            log_file = open(log_file_path, 'w')
            proc = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT)
            processes.append((proc, client, log_file))
            print(f"Started client {client} with PID {proc.pid}")
        except Exception as e:
            print(f"Failed to start client {client}: {e}")

    # Wait for all processes to complete and then close the log files
    for proc, client, log_file in processes:
        proc.wait()
        log_file.close()
        print(f"Client {client} finished with exit code {proc.returncode}")

if __name__ == "__main__":
    run_clients()
