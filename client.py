"""Submit a held-out handwritten digit or inspect the coordinator."""
import argparse
import json
import uuid
import time
import httpx
from common import DATA, limit_threads
limit_threads()
import numpy as np


def display_digit(pixels):
    shades = ' .:-=+*#%@'
    return '\n'.join(''.join(shades[min(9,int(float(x)*9/16))]*2 for x in row) for row in np.array(pixels).reshape(8,8))

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url',default='http://127.0.0.1:8000'); p.add_argument('--index',type=int,default=0)
    p.add_argument('--data',default=DATA); p.add_argument('--status',action='store_true'); p.add_argument('--pixels-json',help='JSON file containing a 64-number array')
    a=p.parse_args()
    with httpx.Client(timeout=5,trust_env=False) as http:
        if a.status:
            r=http.get(a.url+'/status'); print(json.dumps(r.json(),indent=2)); r.raise_for_status()
        else:
            if a.pixels_json:
                with open(a.pixels_json,encoding='utf-8') as f: pixels=json.load(f)
                label=None
            else:
                with np.load(a.data) as d:
                    pixels=d['X_test'][a.index].tolist(); label=int(d['y_test'][a.index])
            print(display_digit(pixels)); print('True label:',label)
            start=time.monotonic(); r=http.post(a.url+'/predict',json={'request_id':uuid.uuid4().hex,'pixels':pixels})
            print(f'HTTP {r.status_code} | {(time.monotonic()-start)*1000:.2f} ms'); print(json.dumps(r.json(),indent=2)); r.raise_for_status()
