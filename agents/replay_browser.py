"""Optional real-browser check of the recorded calls. Requires Playwright and installed Chrome."""
from playwright.sync_api import sync_playwright

from reservations import audit_reservations, read_action
from verify import DATA, EVIDENCE, read_json, read_logs, require, verify_files


def run(page, row, tail):
    page.evaluate("data => window.begin(data)", row["initial"])
    require(page.evaluate("window.snapshot()") == row["initial"]["model"], "Initial state")
    steps = list(row["trace"])
    if tail:
        steps.append({**tail, "calls": tail["verdict"]["calls"]})
    applied = 0
    for step in steps:
        action = read_action(step)
        if action is not None:
            name, args = action
            if name in ("click", "fill"):
                tag = "button" if name == "click" else "input"
                ref = args["id"]
                require(type(ref) is int, "Element ID")
                element = page.locator(f'{tag}[data-ref="{ref}"]')
                if name == "click":
                    element.click()
                else:
                    element.fill(args["text"])
            actual = page.evaluate("window.observe()")
            require(actual == step["calls"][0]["result"], f"{row['key']}, turn {step['turn']}")
            applied += 1
        if step["turn"] == len(row["trace"]):
            require(page.evaluate("window.snapshot()") == row["final"]["model"], row["key"])
    if tail:
        require(page.evaluate("window.snapshot()") == tail["verdict"]["final"]["model"], "Tail")
    return applied


def main():
    verify_files()
    logs = read_logs()
    tails = read_json(DATA / "webcheck.ninth.json")
    audit_reservations(logs, tails)
    ninth = {x["key"]: x for x in tails}
    app = EVIDENCE / "scripts" / "agentbench" / "miniapp.html"
    cases = [r for name in ("browser", "webcheck") for r in logs[name] if r["kind"] == "reserve"]
    blocked = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True, chromium_sandbox=True, args=[
            "--disable-background-networking", "--disable-component-update", "--disable-extensions",
            "--disable-sync", "--host-resolver-rules=MAP * ~NOTFOUND"])
        ctx = browser.new_context(offline=True, service_workers="block",
                                  accept_downloads=False, locale="ru-RU")

        def block(route):
            blocked.append(1)
            route.abort()

        ctx.route("**/*", block)
        page = ctx.new_page()
        page.set_default_timeout(4000)
        page.set_content(app.read_text(encoding="utf-8"))
        n = 0
        for row in cases:
            tail = ninth[row["key"]] if row["mode"] == "flow" else None
            n += run(page, row, tail)
            require(not blocked and page.url == "about:blank", "Unexpected network or navigation")
        print(f"Chrome {browser.version}: {len(cases)} episodes and {len(ninth)} continuations OK.")
        print(f"{n} page observations matched. No page requests.")
        ctx.close()
        browser.close()


if __name__ == "__main__":
    main()
