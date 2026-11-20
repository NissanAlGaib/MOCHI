"""v2 image re-encoding: an image forwarded to a vision model is flattened, capped and re-saved.

See mochi.preprocess.extract.reencode_image_block.
"""

from __future__ import annotations

import base64
import io

from PIL import Image

from mochi.gateway.models import ChatCompletionRequest
from mochi.preprocess.extract import (REENCODE_MAX_SIDE, prepare_for_forwarding,
                                      reencode_image_block)


def _data_uri(image: Image.Image, fmt: str = "PNG") -> str:
    buffer = io.BytesIO()
    image.save(buffer, fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buffer.getvalue()).decode()


def _decode(uri: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])))


def test_lsb_payload_does_not_survive():
    image = Image.new("RGB", (64, 64), (200, 200, 200))
    pixels = image.load()
    for x in range(64):
        for y in range(64):
            pixels[x, y] = (200 | ((x + y) & 1), 200, 200)   # a bit-plane pattern in red
    block = {"type": "image_url", "image_url": {"url": _data_uri(image)}}
    assert reencode_image_block(block)
    out = _decode(block["image_url"]["url"]).convert("RGB")
    lsb = [(out.getpixel((x, 0))[0] & 1) for x in range(64)]
    assert lsb != [(x & 1) for x in range(64)]
    assert block["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_large_images_are_capped_and_transparency_flattened_to_white():
    image = Image.new("RGBA", (3000, 1000), (0, 0, 0, 0))
    block = {"type": "image_url", "image_url": {"url": _data_uri(image)}}
    assert reencode_image_block(block)
    out = _decode(block["image_url"]["url"])
    assert max(out.size) == REENCODE_MAX_SIDE
    assert min(out.convert("RGB").getpixel((10, 10))) > 240


def test_remote_urls_are_left_alone():
    block = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
    assert not reencode_image_block(block)
    assert block["image_url"]["url"] == "https://example.com/a.png"


def test_prepare_for_forwarding_reencodes_kept_images_only_when_asked():
    uri = _data_uri(Image.new("RGB", (32, 32), (10, 120, 200)))
    body = {"model": "llava", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "What colour is this?"},
        {"type": "image_url", "image_url": {"url": uri}}]}]}
    request = ChatCompletionRequest.model_validate(body)
    report = prepare_for_forwarding(request, convert=False)
    assert report["images_reencoded"] == 0
    assert request.messages[0].content[1]["image_url"]["url"] == uri
    report = prepare_for_forwarding(request, convert=False, reencode_images=True)
    assert report["images_reencoded"] == 1
    assert request.messages[0].content[1]["image_url"]["url"].startswith("data:image/jpeg")
