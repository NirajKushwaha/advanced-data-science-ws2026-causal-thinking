## Setup Instructions.

Follow the steps below to download the repository and set up the environment on your computer.

### 1. Install Pixi and Git

If you haven't installed `Pixi` and `Git` yet, follow the installation instructions (for your OS) from their official webpage:
- Pixi: [installation instructions](https://pixi.prefix.dev/latest/#installation) 
- Git: [installation instructions](https://git-scm.com/install/)

### 2. Clone the repository and install the environment.

Open your terminal and run the following commands:

```bash
git clone https://github.com/NirajKushwaha/advanced-data-science-ws2026-causal-thinking.git
cd advanced-data-science-ws2026-causal-thinking
pixi install
```

### 4. Launch JupyterLab

Start JupyterLab by running:

```bash
pixi run jupyter lab
```

### 5. Open JupyterLab in your browser

Once JupyterLab starts, the terminal will display a URL similar to:

```text
http://localhost:8888/lab?token=...
```

Copy the URL from your terminal, paste it into your web browser, and press Enter.


## Testing.

To verify that all dependencies and components have been installed correctly, run the first cell in `test_notebook.ipynb`.


