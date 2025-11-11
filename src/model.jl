using Flux
using Onion
using Einops


@concrete struct Attention
    q_proj; k_proj; v_proj; o_proj
    head_dim; num_key_value_groups
end

function Attention(config)
    (; head_dim, hidden_size, num_attention_heads, num_key_value_heads) = config
    return Attention(
        Dense(hidden_size => num_attention_heads * head_dim; bias=config.attention_bias),
        Dense(hidden_size => num_key_value_heads * head_dim; bias=config.attention_bias),
        Dense(hidden_size => num_key_value_heads * head_dim; bias=config.attention_bias),
        Dense(num_attention_heads * head_dim => hidden_size; bias=false),
        head_dim, num_attention_heads ÷ num_key_value_heads
    )
end

function (layer::Attention)(x::AbstractArray; rope, causal, cache=tuple, kws...)
    q, k, v = layer.q_proj(x), layer.k_proj(x), layer.v_proj(x)
    q, k, v = rearrange.((q, k, v), einops"(d h) l ... -> d l h ..."; d=layer.head_dim)
    q, k = rope.((q, k))
    k, v = cache(k, v)
    k, v = repeat.((k, v), einops"d l h ... -> d l (r h) ..."; r=layer.num_key_value_groups)
    y = Onion.Ops.sdpa(q, k, v; causal, kws...)
    y = rearrange(y, einops"d l h ... -> (d h) l ...")
    o = layer.o_proj(y)
    return o
end


@concrete struct MLP
    up; gate; down
end

function MLP(config)
    (; hidden_size, intermediate_size) = config
    return MLP(
        Dense(hidden_size => intermediate_size; bias=false),
        Dense(hidden_size => intermediate_size; bias=false),
        Dense(intermediate_size => hidden_size; bias=false),
    )
end

function (mlp::MLP)(x::AbstractArray)
    return mlp.down(swish.(mlp.gate(x)) .* mlp.up(x))
end


@concrete struct Block
    prenorm; postnorm; attention; feedforward
end

function Block(config)
    (; hidden_size, rms_norm_eps) = config
    return Block(
        RMSNorm(hidden_size, eps=rms_norm_eps),
        RMSNorm(hidden_size, eps=rms_norm_eps),
        Attention(config),
        MLP(config),
    )
end

function (block::Block)(x::AbstractArray; kws...)
    x = x + block.attention(block.prenorm(x); kws...)
    x = x + block.feedforward(block.postnorm(x))
    return x
end


@concrete struct Model
    encode; rope; blocks; norm; decode; config
end

function Model(config)
    return Model(
        Embedding(config.vocab_size => config.hidden_size),
        RoPE(config.head_dim, config.max_position_embeddings; theta=config.rope_theta),
        ntuple(index -> Block(config), config.num_hidden_layers),
        RMSNorm(config.hidden_size, eps=config.rms_norm_eps),
        Dense(config.hidden_size => config.vocab_size; bias=false),
        config
    )
end

function (model::Model)(tokens::AbstractArray{Int}; kws...)
    x = model.encode(tokens)
    rope = model.rope[1:size(tokens, 1)]
    for block in model.blocks
        x = block(x; rope, kws...)
    end
    return model.decode(model.norm(x))
end

get_model(::Val{:llama}) = Model

function load_tensors!(model::Model, tensors)
    model.encode.weight .= tensors["model.embed_tokens.weight"] |> transpose
    for i in 1:model.config.num_hidden_layers
        f = key -> tensors["model.layers.$(i-1).$key"]
        block = model.blocks[i]
        block.prenorm.weight .= f("input_layernorm.weight")
        block.attention.q_proj.weight .= f("self_attn.q_proj.weight")
        block.attention.k_proj.weight .= f("self_attn.k_proj.weight")
        block.attention.v_proj.weight .= f("self_attn.v_proj.weight")
        block.attention.o_proj.weight .= f("self_attn.o_proj.weight")
        block.postnorm.weight .= f("post_attention_layernorm.weight")
        block.feedforward.up.weight .= f("mlp.up_proj.weight")
        block.feedforward.down.weight .= f("mlp.down_proj.weight")
        block.feedforward.gate.weight .= f("mlp.gate_proj.weight")
    end
    model.norm.weight .= tensors["model.norm.weight"]
    model.decode.weight .= tensors["model.embed_tokens.weight"]
    return model
end
