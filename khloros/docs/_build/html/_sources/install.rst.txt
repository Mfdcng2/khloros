Installation
============

Since **khloros** is not yet published on PyPI, you can install it from a locally built wheel.

1. **Build the wheel**  
   From your project root (where `pyproject.toml` lives), run:

   .. code-block:: bash

      # install build tool if you don’t already have it
      pip install build

      # build only the wheel (no sdist)
      python -m build --wheel

   This will produce a file like:
   'dist/khloros-0.1.0-py3-none-any.whl'

2. **Install the wheel**  
Point `pip` at the wheel file:

.. code-block:: bash

   pip install dist/khloros-0.1.0-py3-none-any.whl

3. **(Optional) Editable install**  
If you plan to develop and iterate on **khloros**, you can install in “editable” mode:

.. code-block:: bash

   pip install -e .

That's it! You can now import `khloros` in your Python code:

.. code-block:: python

import khloros
khloros.initialise_ee("your-google-project-id")

