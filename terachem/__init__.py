try:
    # try loading the box libraries and CUDA libraries
    import libterachem_rt
except ModuleNotFoundError:
    # assume a local TeraChem build on LD_LIBRARY_PATH
    pass
else:
    libterachem_rt.load()
