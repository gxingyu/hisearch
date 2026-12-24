// HiSearch, Appendix C.2. Input lines contain the passage ID and base64-encoded text.
import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Paths;
import java.util.Base64;
import java.util.concurrent.*;
import org.apache.lucene.analysis.TokenStream;
import org.apache.lucene.analysis.standard.StandardAnalyzer;
import org.apache.lucene.analysis.tokenattributes.CharTermAttribute;
import org.apache.lucene.document.*;
import org.apache.lucene.index.*;
import org.apache.lucene.search.*;
import org.apache.lucene.search.similarities.BM25Similarity;
import org.apache.lucene.store.*;

public class PassageBM25 {
    static final StandardAnalyzer analyzer = new StandardAnalyzer();
    static final BM25Similarity similarity = new BM25Similarity(0.9f, 0.4f);

    static String decode(String input) {
        return new String(Base64.getDecoder().decode(input), StandardCharsets.UTF_8);
    }

    static void build(Directory index) throws IOException {
        IndexWriterConfig config = new IndexWriterConfig(analyzer).setSimilarity(similarity);
        config.setOpenMode(IndexWriterConfig.OpenMode.CREATE);
        try (IndexWriter writer = new IndexWriter(index, config)) {
            BufferedReader in = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
            for (String line; (line = in.readLine()) != null;) {
                String[] pair = line.split("\t", 2);
                Document doc = new Document();
                doc.add(new StoredField("id", Long.parseLong(pair[0])));
                doc.add(new TextField("contents", decode(pair[1]), Field.Store.NO));
                writer.addDocument(doc);
            }
        }
    }

    static void search(IndexSearcher searcher, Socket client) {
        try (Socket socket = client) {
            socket.setSoTimeout(10000);
            BufferedReader reader = new BufferedReader(new InputStreamReader(socket.getInputStream(), StandardCharsets.UTF_8));
            BooleanQuery.Builder query = new BooleanQuery.Builder();
            try (TokenStream tokens = analyzer.tokenStream("contents", decode(reader.readLine()))) {
                CharTermAttribute term = tokens.addAttribute(CharTermAttribute.class);
                tokens.reset();
                while (tokens.incrementToken()) {
                    query.add(new TermQuery(new Term("contents", term.toString())), BooleanClause.Occur.SHOULD);
                }
                tokens.end();
            }
            StringBuilder result = new StringBuilder("[");
            for (ScoreDoc hit : searcher.search(query.build(), 3).scoreDocs) {
                if (result.length() > 1) result.append(',');
                result.append('[').append(searcher.doc(hit.doc).get("id")).append(',').append(hit.score).append(']');
            }
            socket.getOutputStream().write(result.append("]\n").toString().getBytes(StandardCharsets.UTF_8));
        } catch (IOException | RuntimeException ex) {
            System.err.println(ex.getMessage());
        }
    }

    public static void main(String[] args) throws IOException {
        try (Directory index = FSDirectory.open(Paths.get(args[1]))) {
            if (args[0].equals("build")) {
                build(index);
                return;
            }
            ExecutorService pool = Executors.newFixedThreadPool(12);
            try (DirectoryReader reader = DirectoryReader.open(index);
                 ServerSocket server = new ServerSocket(Integer.parseInt(args[2]),128,InetAddress.getByName("127.0.0.1"))) {
                IndexSearcher searcher = new IndexSearcher(reader);
                searcher.setSimilarity(similarity);
                while (true) {
                    Socket socket = server.accept();
                    pool.execute(() -> search(searcher, socket));
                }
            } finally {
                pool.shutdown();
            }
        }
    }
}
