"""Dedicated local headless browser with a closed command set. No navigation, file access or model-supplied JS."""
import json,sys
from pathlib import Path
from playwright.sync_api import sync_playwright

def emit(obj):
    print(json.dumps(obj,ensure_ascii=False,allow_nan=False),flush=True)

def run():
    html=Path(__file__).with_name('miniapp.html').read_text()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,chromium_sandbox=True,
            args=['--disable-background-networking','--disable-component-update','--no-default-browser-check',
                  '--disable-sync','--disable-extensions','--disable-default-apps','--host-resolver-rules=MAP * ~NOTFOUND'])
        ctx=browser.new_context(service_workers='block',accept_downloads=False,locale='ru-RU',offline=True)
        blocked=[]
        def block(route):
            blocked.append(1)
            route.abort()
        ctx.route('**/*',block)
        page=ctx.new_page()
        page.set_default_timeout(1800)
        page.set_content(html)
        emit(dict(browser=browser.version,ready=True))
        for s in sys.stdin:
            msg=json.loads(s)
            op=msg['op']
            if op=='quit':
                break
            if op=='begin':
                page.evaluate('(data)=>window.begin(data)',msg['data'])
            error=None
            if op in ('fill','click'):
                ref=msg['args']['id']
                assert type(ref) is int
                tag='input' if op=='fill' else 'button'
                el=page.locator(tag+'[data-ref="'+str(ref)+'"]')
                if el.count()!=1 or not el.is_visible():
                    error='отсутствует элемент нужного типа с таким id'
                elif op=='fill':
                    value=msg['args']['text']
                    assert type(value) is str
                    if not 0<len(value)<=140:
                        error='поле принимает от 1 до 140 символов'
                    else:
                        el.fill(value)
                else:
                    el.click()
            elif op not in ('begin','view'):
                raise RuntimeError('unknown action')
            assert page.url=='about:blank'
            emit(dict(view=page.evaluate('()=>window.observe()'),state=page.evaluate('()=>window.snapshot()'),
                      error=error,blocked_requests=len(blocked)))
        ctx.close()
        browser.close()

if __name__=='__main__':
    run()
