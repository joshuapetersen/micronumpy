from setuptools import setup, Extension
setup(name="umnp_cpy", version="0.1",
      ext_modules=[Extension("umnp_cpy", ["umnp_cpy.c"], extra_compile_args=["/O2", "/arch:AVX2"])])
