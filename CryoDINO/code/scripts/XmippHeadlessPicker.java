import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;

import xmipp.jni.MDLabel;
import xmipp.jni.MDRow;
import xmipp.jni.Particle;
import xmipp.jni.PickingClassifier;

/**
 * Minimal non-interactive bridge to Xmipp's supervised picking API.
 *
 * The Scipion GUI uses this same PickingClassifier JNI class.  Keeping this
 * bridge separate lets the reproducibility runner train with the five supplied
 * support micrographs without opening an interactive Java window.
 */
public final class XmippHeadlessPicker {
    private XmippHeadlessPicker() {}

    private static void usage() {
        throw new IllegalArgumentException(
            "Usage: train <particle_size> <model_root> <support_manifest.tsv> <width> <height> "
            + "| predict <particle_size> <model_root> <query_manifest.tsv>");
    }

    private static List<String[]> readManifest(Path path, int expectedFields) throws IOException {
        List<String[]> rows = new ArrayList<>();
        try (BufferedReader reader = Files.newBufferedReader(path, StandardCharsets.UTF_8)) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.isBlank() || line.startsWith("#")) {
                    continue;
                }
                String[] fields = line.split("\\t", -1);
                if (fields.length != expectedFields) {
                    throw new IllegalArgumentException(
                        "Invalid manifest row in " + path + ": expected " + expectedFields + " tab-separated fields");
                }
                rows.add(fields);
            }
        }
        if (rows.isEmpty()) {
            throw new IllegalArgumentException("Manifest is empty: " + path);
        }
        return rows;
    }

    private static void train(
            int particleSize, String modelRoot, Path manifest, int width, int height) throws Exception {
        List<String[]> entries = readManifest(manifest, 2);
        MDRow[] trainRows = new MDRow[entries.size()];
        for (int index = 0; index < entries.size(); index++) {
            MDRow row = new MDRow();
            row.setValueString(MDLabel.MDL_MICROGRAPH, entries.get(index)[0]);
            row.setValueString(MDLabel.MDL_MICROGRAPH_PARTICLES, entries.get(index)[1]);
            trainRows[index] = row;
        }

        PickingClassifier classifier = new PickingClassifier(particleSize, modelRoot, new MDRow[0]);
        try {
            // Xmipp uses this final support rectangle to sample background
            // negatives.  Use the full support image rather than leaving the
            // rectangle empty, which would produce a positive-only SVM set.
            classifier.train(trainRows, 0, 0, width, height);
        } finally {
            classifier.destroy();
            for (MDRow row : trainRows) {
                row.destroy();
            }
        }
    }

    private static void writePredictions(Path output, Particle[] particles) throws IOException {
        Path parent = output.getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }
        try (BufferedWriter writer = Files.newBufferedWriter(
                output, StandardCharsets.UTF_8, StandardOpenOption.CREATE, StandardOpenOption.TRUNCATE_EXISTING)) {
            for (Particle particle : particles) {
                writer.write(Integer.toString(particle.getX()));
                writer.write('\t');
                writer.write(Integer.toString(particle.getY()));
                writer.write('\t');
                writer.write(Double.toString(particle.getCost()));
                writer.newLine();
            }
        }
    }

    private static void predict(int particleSize, String modelRoot, Path manifest) throws Exception {
        List<String[]> entries = readManifest(manifest, 2);
        PickingClassifier classifier = new PickingClassifier(particleSize, modelRoot, new MDRow[0]);
        for (String[] entry : entries) {
            Particle[] particles = classifier.autopick(entry[0], 90);
            writePredictions(Path.of(entry[1]), particles);
        }
        // Xmipp v6's AutoParticlePicking2 destructor can double-free metadata
        // after a multi-micrograph JNI session. This bridge is one-shot, so
        // leaving the native instance to process teardown avoids that upstream
        // binding bug without retaining anything beyond this Java process.
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 1) {
            usage();
        }
        String command = args[0];
        if (("train".equals(command) && args.length != 6)
                || ("predict".equals(command) && args.length != 4)) {
            usage();
        }
        int particleSize = Integer.parseInt(args[1]);
        String modelRoot = args[2];
        Path manifest = Path.of(args[3]);
        if ("train".equals(command)) {
            train(particleSize, modelRoot, manifest, Integer.parseInt(args[4]), Integer.parseInt(args[5]));
        } else if ("predict".equals(command)) {
            predict(particleSize, modelRoot, manifest);
        } else {
            usage();
        }
    }
}
