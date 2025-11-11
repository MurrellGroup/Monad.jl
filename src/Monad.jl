module Monad

include("load.jl")
include("model.jl")

monad_prompt(input) = "<|im_start|>user\n$input<|im_end|>\n<|im_start|>assistant\n<think>"

function generate(
    model, tokenizer, input;
    io=stdout,
    sampler=argmax,
    max_new_tokens=200,
    verbose=false
)
    prompt = monad_prompt(input)
    tokens = Tokenizers.encode(tokenizer, prompt).ids
    t, n = time(), length(tokens)
    for i in 1:max_new_tokens
        logits_last = model(tokens .+ 1; causal=true)[:, end]
        token_id = sampler(logits_last) - 1
        tokens = [tokens; token_id]
        print(io, Tokenizers.decode(tokenizer, [token_id]))
    end
    verbose && @info "$(round((length(tokens) - n) / (time() - t), digits=2)) tokens/sec"
end

using HuggingFaceApi

function load_monad()
    repo = "PleIAs/Monad"
    config = load_config(cached_download(HuggingFaceURL(repo, "config.json")))
    model = load_model(config, cached_download(HuggingFaceURL(repo, "model.safetensors")))
    tokenizer = load_tokenizer(cached_download(HuggingFaceURL(repo, "tokenizer.json")))
    return model, tokenizer
end

end
