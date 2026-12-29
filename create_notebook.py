#!/usr/bin/env python3
import json

nb = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "colab": {
            "provenance": []
        },
        "tags": []
    },
    "cells": []
}

with open("solve_captcha.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("Notebook created with empty cells")