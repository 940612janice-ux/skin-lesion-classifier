import threading, time, urllib.request, json
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'replit_deploy'))
os.chdir(os.path.join(os.path.dirname(__file__), 'replit_deploy'))

import importlib
app_mod = importlib.import_module('app')
app = app_mod.app

def run_server():
    app.run(host='127.0.0.1', port=8080, debug=False, use_reloader=False)

t = threading.Thread(target=run_server, daemon=True)
t.start()
time.sleep(15)

try:
    r = urllib.request.urlopen('http://127.0.0.1:8080/', timeout=10)
    print('GET / =>', r.status)
except Exception as e:
    print('GET / failed:', e)

try:
    r = urllib.request.urlopen('http://127.0.0.1:8080/test_images?limit=3', timeout=10)
    data = json.loads(r.read())
    print('GET /test_images =>', data['total'], 'total, showing', len(data['images']), 'images')
    for img in data['images'][:2]:
        print(' -', img['filename'], ': gt=', img['ground_truth'])
except Exception as e:
    print('GET /test_images failed:', e)
    data = {'images': [{'filename': 'ISIC_0030371_JPG_jpg.rf.df6c418317794466ee277d4adcf80ed7.jpg'}]}

try:
    req = urllib.request.Request(
        'http://127.0.0.1:8080/predict_test',
        data=json.dumps({'filename': data['images'][0]['filename']}).encode(),
        headers={'Content-Type': 'application/json'}
    )
    r = urllib.request.urlopen(req, timeout=30)
    result = json.loads(r.read())
    print('POST /predict_test => pred=', result['predicted'], ', gt=', result['ground_truth'], ', correct=', result['correct'], ', conf=', result['confidence'])
except Exception as e:
    print('POST /predict_test failed:', e)

print('Done')
