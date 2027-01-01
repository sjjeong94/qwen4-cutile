# Images

Part of the [optimizations](optimizations.md). How to read the numbers: [measuring.md](measuring.md).

Code: `server/images.py`, `model/vision.py`, `kernels/vision.py`, `_encode` in `engine/engine.py`.

A ViT of 27 blocks turns an image into one embedding per 32 x 32 pixels, which take the place of the token embeddings, in the
main model and in the MTP pass.

- **Weights in host memory.** The encoder's 0.89 GB would take the place of 7% of the cached experts all the time. They cross
  PCIe block by block for each image instead, which takes 65 ms in all. Each block is copied on a second stream while the one
  before it is computed: 1024 x 1024 took 275 ms, then 214.
- **Patches and position embeddings on the GPU.** It gets the pixels as bytes. Numpy took 34 ms for 1024 x 1024 and 144 ms for
  2048 x 2048, now it is 151 ms and 1.19 s for the whole encoder.
  The result is the same to the last bit. With fused multiply-adds in the interpolation it was off by 1e-8, and 6 of 60
  answers about plain shapes became vague or wrong, where all 60 had been right.
- **Several images together.** The images that a step needs go through the blocks together, as many as have the tokens of the largest
  one, so the weights cross PCIe once: 8 of 256 x 256 took 568 ms, now 73; 4 of 512 x 512 took 286 ms, now 113. From
  1024 x 1024 on the computation is what takes the time (3 images: 454 ms, now 446).
- **Kept for the next turn.** Each turn of a chat sends all of its images again. The server knows the last ones (16,384 tokens, 64 MB
  of RAM at most) by the hash of the data: it does not decode them again, nor encode them where the prefix cache ends inside an
  image, as it often does in short prompts. The same question again about 1024 x 1024: 226 ms, now 51; about a JPEG of 12
  megapixels: 177 ms, now 35.
- **In the workspace of prefill.** The largest image needs 0.41 GB, less than a chunk of 4,096 tokens, so no expert slots are
  lost for it.
- **Just before the step that needs it**, and not at all if the prefix cache has the image: its key contains the image's
  hash. The next question about a picture takes 0.03 s to the first token.
- **Others go on.** Requests that decode have their steps [between the encoder's blocks](scheduling.md#decode-steps-during-a-prefill-step).
  Beside an image of 2048 x 2048 the longest pause of a stream is 0.14 s, and was 1.29 s when the blocks were queued without
  waiting for each.

| Image | Tokens | Encoder |
|---|---|---|
| 512 x 512 | 256 | 0.07 s |
| 1024 x 1024 | 1,024 | 0.15 s |
| 1440 x 1440 | 2,025 | 0.40 s |
| 2048 x 2048 | 4,096 | 1.2 s |

All patches attend to all others, so the time grows faster than the image. That is why the default limit (`--max-image-tokens`)
is 4,096 tokens and not the model's 16,384. Decoding a JPEG of 12 megapixels and scaling it down takes the server another 0.2 s, on
a thread of its own.

Against transformers in f32 the embeddings have a median cosine of 0.9999 or more (`tests/test_qwen4_vision.py`). Sizes are chosen
as in transformers' `smart_resize`. The scaling itself is Pillow's bicubic filter.

**Not possible:** URLs, as a client could make the server read from its own network; and `<|image_pad|>` in the text of a message,
which the tokenizer would turn into the token that stands for an image.
