using JSON
using SafeTensors
import HuggingFaceTokenizers as Tokenizers

load_config(path::AbstractString) = (; Dict(Symbol(k) => v for (k, v) in JSON.parsefile(path))...)
load_tensors(path::AbstractString) = SafeTensors.deserialize(path)

get_model(model_type) = get_model(Val(Symbol(model_type)))
get_model(::Val{model_type}) where model_type = throw(ArgumentError("Unknown model type: $(model_type)"))

function load_model(config, safetensors_path::AbstractString)
    model = get_model(Val(Symbol(config.model_type)))(config)
    tensors = load_tensors(safetensors_path)
    load_tensors!(model, tensors)
    return model
end

load_model(config_path::AbstractString, safetensors_path::AbstractString) = load_model(load_config(config_path), safetensors_path)
load_model(path::AbstractString) = load_model(joinpath(path, "config.json"), joinpath(path, "model.safetensors"))

function load_tokenizer(path::AbstractString)
    tokenizer_path = isdir(path) ? joinpath(path, "tokenizer.json") : path
    return Tokenizers.from_file(Tokenizers.Tokenizer, tokenizer_path)
end
