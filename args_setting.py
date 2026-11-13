import argparse
import torch

parser = argparse.ArgumentParser(description='args_setting')

device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'

# Train args
parser.add_argument('--DEVICE', type=str, default=device)
parser.add_argument('--epoch', type=int, default=2000)
parser.add_argument('--lr', type=float, default=0.0002)
parser.add_argument('--batch_size', type=int, default=4)  
parser.add_argument('--patch_size', type=int, default=256)  
parser.add_argument('--task', type=str, default='CT-MRI')
args = parser.parse_args()