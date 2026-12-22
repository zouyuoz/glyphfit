import base64
import io
import math
import re
import threading
import unittest
from urllib.request import urlopen
from urllib.error import HTTPError
from http.server import HTTPServer
from PIL import Image
import torch
from torch.utils.data import DataLoader
from outputs.glyphfit.demo import Handler
from outputs.glyphfit.ocr_data import OCRDataset, TOTAL


class TestDemo(unittest.TestCase):
    def test_demo(self):
        with HTTPServer(('127.0.0.1', 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever,daemon=True)
            thread.start()
            try:
                base = f'http://127.0.0.1:{server.server_port}/?'
                html = urlopen(base+'word=ABCD').read().decode()
                links = re.findall(r'src="data:image/png;base64,([^"]+)"',html)
                self.assertEqual(html.count('class="copy"'),8)
                self.assertIn('navigator.clipboard.write', html)
                self.assertNotIn('download=', html)
                self.assertEqual(len(links),8)
                for data in links:
                    image = Image.open(io.BytesIO(base64.b64decode(data)))
                    self.assertEqual((image.size,image.mode),((120,100),'RGB'))
                    image.verify()
                with urlopen(base+'word=&random=1') as response:
                    self.assertRegex(response.url,r'word=[a-z]{4}$')
                with self.assertRaises(HTTPError) as error:
                    urlopen(base+'word=aaa')
                self.assertEqual(error.exception.code,400)
            finally:
                server.shutdown()
                thread.join()

    def test_workers(self):
        self.assertEqual(math.gcd(104729, TOTAL),1)
        ds = OCRDataset(12)
        loader = DataLoader(ds,batch_size=12,num_workers=2,persistent_workers=True)
        x,y = next(iter(loader))
        self.assertEqual(tuple(x.shape),(12,3,100,120))
        self.assertEqual(tuple(y.shape),(12,4))
        self.assertTrue(torch.equal(ds[0][0],x[0]))
        ds.set_epoch(1)
        x2,y2 = next(iter(loader))
        self.assertFalse(torch.equal(y,y2))
        self.assertTrue(torch.equal(ds[0][0],x2[0]))
        val = OCRDataset(12,split='val')
        fixed = val[0]
        val.set_epoch(1)
        self.assertTrue(torch.equal(fixed[0],val[0][0]))
        self.assertTrue(torch.equal(fixed[1],val[0][1]))
