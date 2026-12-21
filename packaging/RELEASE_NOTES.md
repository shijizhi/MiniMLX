## Muse Glimmer 1.5

- Run Glimmer text, images and video with the MiniMLX runtime. Image and video
  generation support streaming, including prompts with both input types.
- Select a compatible DFlash-2 checkpoint in the model's **Draft model**
  setting to enable speculative decoding for text requests.
- Fix a startup issue where capability inspection initialized Metal before
  loading any model.

Local Metal tests verify text and multimodal generation and compare DFlash-2
with ordinary greedy decoding on small checkpoints. Full 30B validation is pending.
