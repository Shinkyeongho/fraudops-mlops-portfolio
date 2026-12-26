"""The throwaway MariaDB of start_db.sh. It listens on this computer only."""

import pymysql

SOCKET, HOST, PORT, NAME = '/tmp/deep-mysql.sock', '127.0.0.1', 33306, 'fraudops'
USE_UTC = "SET time_zone='+00:00'"


def connect(**options) -> pymysql.Connection:
    """As administrator, to prepare and to inspect. The DAG itself signs in with its own two accounts."""
    return pymysql.connect(unix_socket=SOCKET, user='root', database=NAME, **options)
