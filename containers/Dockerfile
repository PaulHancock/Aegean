FROM python:3.12


LABEL maintainer="Paul Hancock <paul.hancock@curtin.edu.au>"

# non-python dependencies
RUN apt update && \
    apt-get autoremove -y && \
    apt-get clean

ARG gitargs=''
RUN pip install --no-cache-dir git+https://github.com/PaulHancock/Aegean.git${gitargs}