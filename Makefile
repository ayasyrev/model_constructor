.ONESHELL:
SHELL := /bin/bash

pypi: dist
	uv publish dist/*

dist: clean
	uv build

clean:
	rm -rf dist
