"""允许 ``python -m stove_guard`` 直接运行。"""

from .cli import main

raise SystemExit(main())
