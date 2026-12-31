# Offline mode

`offline` is the default mode. Nothing has to be switched on.

## What works

Research, checks, comparisons, history and reports over your own files. No model is needed. For
written answers, use a model on the same computer:

```python
tw = ThinkAirson({"provider": "ollama", "model": "qwen2.5:0.5b"})
```

Install the package and pull the model while you still have a connection.

## What is refused

- Model and search providers that are declared as network providers
- An Ollama server on another computer, and Ollama cloud models
- An `openai-compatible` server, even on this computer, unless you set `compatible_is_local`. Such
  servers often forward to a cloud service, and ThinkAirson cannot find out
- `urls=`
- Files and databases on Windows network paths

ThinkAirson never changes the mode by itself, and never falls back to another provider.

## How it is enforced

Two layers, both in the engine:

1. Providers must declare whether they use the network. Offline, the registry does not hand out one
   that does.
2. While provider code runs, a Python audit hook blocks connections and name lookups to anything but
   this computer.

The second layer catches mistakes. It is not a sandbox: a provider that starts its own threads or
processes, or native code that opens sockets itself, can get around it. If you need a guarantee,
block the program in your firewall too.

A mapped network drive looks like a local folder, so reading a file from it is not refused.
