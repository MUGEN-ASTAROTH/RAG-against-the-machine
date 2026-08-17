from tqdm import tqdm
from time import sleep

RED    = "\033[91m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
BLUE   = "\033[94m"
CYAN   = "\033[96m"
RESET = "\033[0m"

for i in tqdm(range(100), desc=f"{RED}Processing"):
    sleep(0.1)  # Simulate some work being done     
print("Done")