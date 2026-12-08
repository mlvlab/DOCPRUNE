# Adapted from MMLongBench-Doc (https://github.com/mayubo2333/MMLongBench-Doc, Apache-2.0), with modifications.
_client = None


def extract_answer(question, output, prompt, model_name="gpt-4o"):
    # The OpenAI client is created lazily so that importing this module (or running
    # without --client_use) does not require the `openai` package or OPENAI_API_KEY.
    global _client
    try:
        if _client is None:
            from openai import OpenAI
            _client = OpenAI()
        response = _client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                },
                {
                    "role": "assistant",
                    "content": "\n\nQuestion:{}\nAnalysis:{}\n".format(question, output)
                }
            ],
            temperature=0.0,
            max_tokens=256,
            top_p=1,
            frequency_penalty=0,
            presence_penalty=0
        )
        response = response.choices[0].message.content
    except:
        response = "Failed"

    return response
