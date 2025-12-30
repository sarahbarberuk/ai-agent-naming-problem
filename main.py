from vllm import LLM, SamplingParams

def main():
    # You can replace this later with the full Nemotron model
    model_name = "nvidia/Nemotron-3-8B-Base"  # smaller model for first test

    print(f"Loading model: {model_name} ...")
    llm = LLM(model=model_name)

    sampling_params = SamplingParams(
        temperature=0.7,
        max_tokens=120,
    )

    prompt = "Suggest 5 creative and brandable names for a coffee subscription service."

    print("Generating...")
    outputs = llm.generate([prompt], sampling_params)

    for output in outputs:
        print("\n=== MODEL OUTPUT ===")
        print(output.outputs[0].text)

if __name__ == "__main__":
    main()
