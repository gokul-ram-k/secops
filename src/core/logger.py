import logging
import sys

def _setup_logger():
    # We use a unique name to avoid conflicts with library loggers
    l = logging.getLogger("agentic_rag_app") 
    if not l.handlers:
        l.setLevel(logging.INFO)
        fmt = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        l.addHandler(sh)
    return l

# This is the OBJECT we want to import everywhere
logger = _setup_logger()