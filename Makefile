SHELL := /bin/bash

PLINY_LAUNCH = source ../../install/setup.bash && ros2 launch pliny pliny.launch.py
MAP = $(CURDIR)/maps/known-env

.PHONY: demo-command-no-voice demo-command-voice demo-explore

demo-command-no-voice:
	$(PLINY_LAUNCH) mode:=command map:="$(MAP)" voice:=false

demo-command-voice:
	$(PLINY_LAUNCH) mode:=command map:="$(MAP)" voice:=true

demo-explore:
	$(PLINY_LAUNCH) mode:=explore xml:="$$HOME/ament_ws/src/cs685_fall26_materials/casas/large_house/large_house.xml" map:=./maps/demo
	