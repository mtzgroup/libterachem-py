set -a; [ -f .env ] && . ./.env; set +a
# Keep bytecode out of the source tree, which meson's install_subdir would otherwise package.
export PYTHONPYCACHEPREFIX="${PIXI_PROJECT_ROOT:-$PWD}/.pycache"
