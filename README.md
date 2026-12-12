## adversarial Pangram

<p align="center">
  <img src=".assets/results.png" width="300" align="middle" alt="">
  <img src=".assets/demo.gif" width="300" align="middle" alt="">
</p>

You can adversarially attack an AI text detection classifier. In the above figure, I use [QUEST's](https://arxiv.org/abs/2406.00049) Monte Carlo sampling method against OpenPangram.

I'm using Muse Ember 1.1 (free on OpenRouter) with Alpaca prompts, and running the OpenPangram RoBERTa classifier locally. Experiments take 20 minutes on a MacBook M2.

On 10 Alpaca prompts, we can drop the average OpenPangram score from 0.87 to 0.559.

### next steps

- Use these generations as DPO pairs?
  - E.g. fine-tune an Inkling Mini to evade Pangram
- Reverse-engineeer rubrics to write-out what the Pangram classifier is thinking? Like [OpenAI's Argo](https://openai.com/safety-alignment/argo/)?
- Throw autoresearch at this, see what happens
- Better adversarial attacks?
    - More clever methods than QUEST?
    - What if I have access to model weights?
    - What if I use the classifier logits?
    - Does this work on better detectors? OpenPangram Llama 3.2? Pangram API?

### setup

```sh
# run on Muse Ember via OpenRouter (needs OPENROUTER_API_KEY, HF_TOKEN)
uv run python src/alpaca_experiment.py \
  --backend openrouter --rewrites 50 \
  --output results/muse-repro

uv run python src/render_alpaca.py results/muse-repro --plot-only

# run on Inkling via Tinker (needs TINKER_API_KEY)
uv run python src/alpaca_experiment.py \
  --backend tinker-prefill --prompts 128 --rewrites 50 --completion-tokens 250 \
  --system-prompt 'Talk like a human. Answer briefly, within 250 words.' \
  --output results/inkling-repro

uv run python src/live_report.py results/inkling-repro --prompts 128
```

### references

All code written by AI.

- https://huggingface.co/pangram/editlens_Llama-3.2-3B
- https://huggingface.co/pangram/editlens_roberta-large
- https://huggingface.co/datasets/tatsu-lab/alpaca

- OpenPangram - https://arxiv.org/abs/2510.03154
    - https://www.pangram.com/blog/introducing-open-pangram
    - https://github.com/pangramlabs/EditLens
- Pangram tech report - https://arxiv.org/abs/2607.27183
- QUEST - https://arxiv.org/abs/2406.00049

### appendix

I also added results with Inkling 2 Mini using the Tinker API (roughly $0.67 and 5min for a 128 prompts with 50 rounds of rewrites)

<p align="center">
  <img src=".assets/results-inkling.png" width="300" align="middle" alt="">
</p>

Does it scale? Check out my extrapolation:

<p align="center">
  <img src=".assets/results-inkling-extrapolate-2.png" width="300" align="middle" alt="">
</p>