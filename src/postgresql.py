from sqlalchemy import create_engine


# PostgreSQL connection details
username = 'postgres'
password = 'santlal'
host = 'localhost'
port = '5432'
database = 'bikesharing'

# Create SQLAlchemy engine
#engine = create_engine(f'postgresql+psycopg2://{username}:{password}@{host}:{port}/{database}')
def engine():
    return create_engine(f'postgresql+psycopg2://{username}:{password}@{host}:{port}/{database}')
