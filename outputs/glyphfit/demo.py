"""Local browser demo for the four-letter renderer."""
import argparse
from base64 import b64encode
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
import random
import re
import string
from urllib.parse import parse_qs, urlsplit

if __package__:
    from .generate import generate
else:
    from generate import generate

PAGE = """<!doctype html>
<html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>四字母樣本室</title>
<style>
@font-face{font-family:"Spicy Rice";src:url("/SpicyRice-Regular.ttf") format("truetype");font-display:swap}
:root{--blue:#026CDF}
:focus-visible{outline:2px solid var(--blue);outline-offset:2px}
::selection{background:var(--blue);color:white}
*{box-sizing:border-box}body{margin:0;background:#f6f6f6;color:#202020;font:16px system-ui,sans-serif}
main{max-width:712px;margin:6vh auto;padding:0 24px}h1{font-size:30px;margin:10px 0 22px}
header,form,.bar,figcaption{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header{color:var(--blue);font-weight:750;letter-spacing:2px;font-size:13px}
header:before{content:"Aa";background:var(--blue);color:white;padding:8px;border-radius:10px;letter-spacing:0}
input,button{height:48px;border:1px solid #d4d4d4;border-radius:10px;background:white;color:inherit;font:inherit;padding:0 18px}
input{font:normal 30px "Spicy Rice",serif;letter-spacing:.04em;padding-left:8px;text-indent:10px;min-width:120px;flex:1;text-transform:lowercase}
button{font-weight:600;cursor:pointer}button:hover{border-color:var(--blue)}
.primary{background:var(--blue);color:white;border-color:var(--blue)}.primary:hover{text-decoration:underline}
.bar,figcaption{justify-content:space-between}.bar{margin:32px 0 14px}h2{font-size:18px;margin:0}
small,figcaption{color:#606060;font-size:14px}section{display:grid;grid-template-columns:repeat(4,1fr);gap:16px}
figure{margin:0;padding:12px;border:1px solid #e5e5e5;background:white;border-radius:14px}
img{width:120px;height:100px;display:block;border-radius:0;margin:auto}figcaption{max-width:120px;margin:auto}figcaption{padding-top:10px}
.copy{color:var(--blue);border:0;padding:0;height:auto;font:inherit;flex:none}.copy:hover{text-decoration:underline}p{color:#b33928}
@media(max-width:680px){section{grid-template-columns:repeat(2,1fr);gap:10px}main{padding:0 14px}input{flex-basis:100%}button{flex:1}figure{padding:8px}}
@media(max-width:315px){section{grid-template-columns:1fr}}
</style><main><header>GLYPHFIT</header><h1>四字母樣本室</h1>
<form action="/" method="get">
<input name="word" aria-label="四個英文字母" value="@WORD@" pattern="[a-zA-Z]{4}" required title="請輸入四個英文字母" autocomplete="off" spellcheck="false">
<button class="primary">生成樣本</button>
<button name="random" value="1" formnovalidate>隨機四字母</button></form>
@ERROR@<div class="bar"><h2>@WORD@ · 8 張樣本</h2><small>Spicy Rice　120 × 100 px</small></div>
<section>@CARDS@</section><p id="notice" role="alert"></p></main>
<script>
for (const button of document.querySelectorAll('.copy')) {
  button.addEventListener('click', async () => {
    const notice = document.getElementById('notice');
    notice.textContent = '';
    clearTimeout(button.resetTimer);
    try {
      const src = button.closest('figure').querySelector('img').src;
      const bytes = Uint8Array.from(atob(src.split(',')[1]), c => c.charCodeAt(0));
      const png = new Blob([bytes], {type: 'image/png'});
      await navigator.clipboard.write([new ClipboardItem({'image/png': png})]);
      button.textContent = '已複製';
    } catch {
      button.textContent = '複製失敗';
      notice.textContent = '請使用 localhost 或 HTTPS 開啟，並允許剪貼簿權限。也可對圖片按右鍵，選擇「複製圖片」。';
    }
    button.resetTimer = setTimeout(() => button.textContent = '複製 PNG', 1800);
  });
}
</script></html>"""


def page(word, error=False):
    cards = []
    for i in range(1, 9):
        buffer = BytesIO()
        image, _ = generate(word)
        image.save(buffer, format='PNG')
        url = 'data:image/png;base64,' + b64encode(buffer.getvalue()).decode()
        cards.append(f'<figure><img alt="{word} 樣本 {i}" src="{url}">'
                     f'<figcaption>#{i:02d}<button type="button" class="copy" aria-live="polite">複製 PNG</button></figcaption></figure>')
    return (PAGE.replace('@WORD@', word).replace('@CARDS@', ''.join(cards))
            .replace('@ERROR@', '<p>請輸入四個英文字母。</p>' if error else '')).encode()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == '/SpicyRice-Regular.ttf':
            font = (Path(__file__).parent/'assets/SpicyRice-Regular.ttf').read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', 'font/ttf')
            self.send_header('Content-Length', str(len(font)))
            self.end_headers()
            self.wfile.write(font)
            return
        if url.path != '/':
            return self.send_error(404)
        args = parse_qs(url.query, keep_blank_values=True)
        if 'random' in args:
            word = ''.join(random.choices(string.ascii_lowercase, k=4))
            self.send_response(303)
            self.send_header('Location', '/?word='+word)
            self.end_headers()
            return
        word = args.get('word', ['baxo'])[0]
        valid = bool(re.fullmatch('[a-zA-Z]{4}', word))
        body = page(word.lower() if valid else 'baxo', not valid)
        self.send_response(200 if valid else 400)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8765)
    with HTTPServer(('127.0.0.1', parser.parse_args().port), Handler) as server:
        print(f'http://127.0.0.1:{server.server_port}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
