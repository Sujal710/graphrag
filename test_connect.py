from neo4j import GraphDatabase

def test_neo4j_connection(uri, username, password):
    try:
        driver = GraphDatabase.driver(
            uri,
            auth=(username, password),
            connection_timeout=15
        )
        with driver.session() as session:
            result = session.run("RETURN 'Connected successfully' as message")
            print(result.single()["message"])
        driver.close()
        return True
    except Exception as e:
        print(f"Connection failed: {str(e)}")
        return False

# Test the connection

# If that fails, try with your AuraDB URI
uri = "neo4j+s://94f2385b.databases.neo4j.io"

if test_neo4j_connection(uri, "neo4j", "j9p92ehbTsnqGYxMplp6qDbDKq2gOYg4ov0Zk7hrTT8"):
    print("\nConnection successful! Please update your code with the working URI.")
else:
    print("\nTrying with AuraDB URI...")
    uri = "neo4j://127.0.0.1:7687"
    if test_neo4j_connection(uri, "neo4j", "sujal710"):
        print("\nAuraDB connection successful! Please use this URI in your code.")
    else:
        print("\nBoth connection attempts failed. Please check:")
        print("1. Is Neo4j running locally?")
        print("2. If using AuraDB, is the instance running?")
        print("3. Are the credentials correct?")
        print("4. Is your IP whitelisted in AuraDB (if applicable)?")
        print("5. Are there any firewall or network restrictions?")