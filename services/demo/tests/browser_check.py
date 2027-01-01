"""Clicks through the demo page in Chrome: every tab, version comparison, trim, recording, live model change.

Needs a running page and API, Chrome, and `pip install playwright`. Not part of pytest; CI runs it on Windows.
    python services/demo/tests/browser_check.py [http://127.0.0.1:8080]
"""
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
SAMPLES = Path(__file__).resolve().parents[1] / "samples"
sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", args=[
            "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
            "--autoplay-policy=no-user-gesture-required"])
        page = browser.new_context(viewport={"width": 1440, "height": 820}).new_page()
        page.set_default_timeout(30_000)
        expect.set_options(timeout=30_000)
        page.on("pageerror", lambda e: errors.append(str(e)))
        tab = lambda name: page.get_by_role("tab", name=name, exact=True).click()  # noqa: E731
        button = lambda name: page.get_by_role("button", name=name, exact=True)  # noqa: E731
        rows = page.locator(".row > :last-child")

        page.goto(URL)
        button("This is the AI voice").first.click()
        button("Ask the models").click()
        expect(page.locator("#skor")).to_contain_text("Version 3")
        print("guess ok")

        tab("Recordings")
        clips = page.locator("#panel .clip")
        for i in range(clips.count()):
            clips.nth(i).click()
            expect(clips.nth(i)).to_have_attribute("aria-pressed", "true")
            expect(page.locator("#name")).to_have_text(clips.nth(i).locator("span").evaluate("e => e.firstChild.textContent"))
            button("All").click()
            button("Check recording").click()
            expect(rows).to_have_count(3)
            print(" ", page.locator("#name").inner_text(), rows.all_inner_texts(), page.locator("#truth").inner_text())
        page.get_by_role("button", name="Kokoro, Bella").click()
        expect(page.locator("#name")).to_have_text("Kokoro, Bella")
        button("All").click()
        button("Check recording").click()
        expect(rows).to_have_text(["Real voice", "AI-generated", "AI-generated"])
        print("recordings ok")

        page.locator(".tools select").select_option("2")
        page.locator(".specBox").click(position={"x": 300, "y": 60})
        page.wait_for_function("parseFloat(document.querySelector('.specBox').lastChild.style.left) > 35")
        button("Trim").click()
        page.locator(".trim input").first.fill("1.5")
        button("Use this part").click()
        expect(page.locator("#name")).to_have_text("Kokoro, Bella, part")
        button("Check recording").click()
        expect(rows).to_have_count(3)
        print("playback and trim ok")

        tab("Upload")
        page.locator("input[type=file]").set_input_files(SAMPLES / "ai1.wav")
        expect(page.locator("#name")).to_have_text("ai1.wav")
        button("Check recording").click()
        expect(rows).to_have_text(["Real voice", "AI-generated", "AI-generated"])
        page.locator("input[type=file]").set_input_files({"name": "x.mp3", "mimeType": "audio/mpeg", "buffer": b"no audio"})
        expect(page.locator("#name")).to_have_text("x.mp3")
        button("Check recording").click()
        expect(page.locator("#result")).to_contain_text("could not decode audio")
        print("upload ok")

        tab("Record")
        button("Start recording").click()
        page.wait_for_timeout(1500)
        button("Pause recording").click()
        button("Resume").click()
        expect(page.locator("#name")).to_have_text("Recording 1")
        button("Check recording").click()
        expect(rows).to_have_count(3)
        print("record ok")

        if button("Change").is_visible():
            button("Change").click()
            button("Publish Version 2").click()
            expect(page.locator("#mMsg")).to_contain_text("Write a name")
            page.get_by_label("Approved by").fill("CI")
            button("Publish Version 2").click()
            expect(page.locator("#mMsg")).to_contain_text("Version 2 is live")
            button("Roll back to Version 1").click()
            expect(page.locator("#mMsg")).to_contain_text("Version 1 is live")
            button("Close").click()
            print("live model change ok")
        else:
            print("live model change: not available (the API does not use the registry)")

        button("Reset").click()
        expect(page.locator(".tally")).to_contain_text("One recording is a person")
        width = page.evaluate("document.documentElement.scrollWidth - innerWidth")
        browser.close()
    assert not errors, errors
    assert width <= 0, f"page is {width} px too wide"
    print("no page errors")


if __name__ == "__main__":
    main()
