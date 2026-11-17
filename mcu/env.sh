# Source this to build with the installed nRF Connect SDK (v3.0.2) without nrfutil.
export NCS=/opt/nordic/ncs/v3.0.2
export TC=/opt/nordic/ncs/toolchains/ef4fc6722e
export PATH=$TC/bin:$TC/opt/zephyr-sdk/arm-zephyr-eabi/bin:$PATH
export ZEPHYR_BASE=$NCS/zephyr
export ZEPHYR_TOOLCHAIN_VARIANT=zephyr
export ZEPHYR_SDK_INSTALL_DIR=$TC/opt/zephyr-sdk
