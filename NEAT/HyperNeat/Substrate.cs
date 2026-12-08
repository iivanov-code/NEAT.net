using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using NEAT.Net.Abstrations;
using NEAT.Net.Abstrations.Interfaces;
using NEAT.Net.Networks;
using ActivationTypes = ANN.Net.Abstractions.Enums.ActivationTypes;
using NodeType = ANN.Net.Abstractions.Enums.NodeType;

namespace NEAT.Net.HyperNeat
{
    /// <summary>
    /// Geometry of the network HyperNEAT builds: layers of nodes at positions in space and the layers that are
    /// connected. An evolved CPPN (compositional pattern-producing network, an ordinary NEAT genome) is queried with
    /// the coordinates of the two ends of every possible connection and gives its weight, so the weights follow the
    /// geometry of the problem (symmetry, repetition, locality) and the network can be far larger than the genome.
    /// <para>
    /// The CPPN gets the coordinates of the source node, then of the target node, then (with
    /// <see cref="DeltaInputs"/>) the differences target - source of every coordinate, then (with
    /// <see cref="DistanceInput"/>) the distance between them. Its outputs are the weight, then (with
    /// <see cref="Biases"/>) the bias of the target node, queried with the source at the origin, then (with
    /// <see cref="LinkExpressionOutput"/>) whether the connection exists. Outputs are clamped to [-1, 1]; a CPPN with
    /// tanh outputs (see <see cref="CreateCppnSettings"/>) uses that whole range
    /// </para>
    /// </summary>
    public class Substrate
    {
        /// <param name="layers">The input layer, any hidden layers and the output layer, in this order</param>
        public Substrate(params SubstrateLayer[] layers)
        {
            ArgumentNullException.ThrowIfNull(layers);

            Layers = layers.ToArray();
            if (Layers.Count < 2) throw new ArgumentException("A substrate needs an input and an output layer", nameof(layers));
            if (Layers.Any(x => x == null)) throw new ArgumentException("A layer is missing", nameof(layers));

            Dimensions = Layers[0].Positions[0].Length;
            if (Dimensions == 0) throw new ArgumentException("Nodes need at least one coordinate", nameof(layers));
            if (Layers.SelectMany(x => x.Positions).Any(x => x.Length != Dimensions))
                throw new ArgumentException("Every node needs the same number of coordinates", nameof(layers));

            LayerConnections = Enumerable.Range(0, Layers.Count - 1).Select(i => new SubstrateConnection(i, i + 1)).ToList();
        }

        public IReadOnlyList<SubstrateLayer> Layers { get; }

        /// <summary>
        /// Number of coordinates of every node
        /// </summary>
        public int Dimensions { get; }

        public int InputCount => Layers[0].Count;

        public int OutputCount => Layers[^1].Count;

        /// <summary>
        /// Pairs of layers whose nodes are all connected, every node of the first to every node of the second; each
        /// layer to the next one by default. Connections go forward only (from a lower layer index to a higher one)
        /// </summary>
        public IList<SubstrateConnection> LayerConnections { get; }

        /// <summary>
        /// Without <see cref="LinkExpressionOutput"/> (classic HyperNEAT), connections whose CPPN output is at most this in absolute value
        /// are left out, and larger outputs are scaled from (threshold, 1] to (0, <see cref="MaxWeight"/>]
        /// </summary>
        public float WeightThreshold { get; set; } = 0.2f;

        /// <summary>
        /// Weight of a connection (and bias) whose CPPN output is 1
        /// </summary>
        public float MaxWeight { get; set; } = 3f;

        /// <summary>
        /// The CPPN also gives the bias of every hidden and output node
        /// </summary>
        public bool Biases { get; set; } = true;

        /// <summary>
        /// The CPPN gets the distance between the two nodes as an extra input, which makes locality easy to express
        /// </summary>
        public bool DistanceInput { get; set; } = true;

        /// <summary>
        /// The CPPN also gets the difference target - source of every coordinate, which makes relations such as
        /// "the node one step to the left" easy to express
        /// </summary>
        public bool DeltaInputs { get; set; } = true;

        /// <summary>
        /// The CPPN has an extra output that decides whether a connection exists (it does when the output is
        /// positive), instead of leaving out connections with small weights (the link expression output of
        /// Verbancsics and Stanley). Expressed connections take the weight output times <see cref="MaxWeight"/>.
        /// On by default: CPPNs find sparse patterns of connections far more easily this way than by keeping their
        /// weight output near 0 wherever there should be no connection
        /// </summary>
        public bool LinkExpressionOutput { get; set; } = true;

        public ActivationTypes InputActivation { get; set; } = ActivationTypes.Identity;

        public ActivationTypes HiddenActivation { get; set; } = ActivationTypes.HyperbolicTangens;

        public ActivationTypes OutputActivation { get; set; } = ActivationTypes.Sigmoid;

        /// <summary>
        /// How the substrate network trains when it is trained with backpropagation; only the optimizer, the loss
        /// and soft-max of the outputs are used
        /// </summary>
        public PhenotypeSettings NetworkSettings { get; set; } = new PhenotypeSettings();

        /// <summary>
        /// How the CPPN genome becomes a network; its activations come from its genes
        /// </summary>
        public PhenotypeSettings CppnSettings { get; set; } = new PhenotypeSettings();

        public int CppnInputCount => ((DeltaInputs ? 3 : 2) * Dimensions) + (DistanceInput ? 1 : 0);

        public int CppnOutputCount => 1 + (Biases ? 1 : 0) + (LinkExpressionOutput ? 1 : 0);

        /// <summary>
        /// Number of possible connections, the size of the network before connections are left out
        /// </summary>
        public int ConnectionCount => LayerConnections.Sum(x => Layers[x.From].Count * Layers[x.To].Count);

        /// <summary>
        /// NEAT settings suited to CPPNs: hidden nodes choose between the sigmoid, tanh, Gaussian, sine and identity
        /// (symmetry, repetition and smooth variation), and outputs use tanh so weights can be negative. Weights start
        /// in [-1, 1] and are perturbed by up to 0.5 (instead of 5 and 2.5), and nodes and connections are added more
        /// often: a CPPN is a small network whose outputs must stay finely balanced over the whole substrate
        /// </summary>
        public static NeatSettings CreateCppnSettings()
        {
            return new NeatSettings
            {
                HiddenActivations = new List<ActivationTypes>
                {
                    ActivationTypes.Sigmoid,
                    ActivationTypes.HyperbolicTangens,
                    ActivationTypes.Gaussian,
                    ActivationTypes.Sinusoid,
                    ActivationTypes.Identity
                },
                OutputActivations = new List<ActivationTypes> { ActivationTypes.HyperbolicTangens },
                InitialWeightRange = 1,
                WeightPerturbation = 0.5f,
                AddNodeRate = 0.05f,
                AddConnectionRate = 0.1f
            };
        }

        /// <summary>
        /// Minimal CPPN genome for this substrate: every input and the bias connected to every output
        /// </summary>
        public Genome CreateCppn(IInnovationGenerator generator, NeatSettings settings = null)
        {
            Validate();
            return Genome.CreateMinimal(CppnInputCount, CppnOutputCount, generator, true, settings ?? CreateCppnSettings());
        }

        /// <summary>
        /// Throws when the substrate cannot be built
        /// </summary>
        public void Validate()
        {
            Check(WeightThreshold >= 0 && WeightThreshold < 1, WeightThreshold, nameof(WeightThreshold), "Must be in [0, 1)");
            Check(MaxWeight > 0 && float.IsFinite(MaxWeight), MaxWeight, nameof(MaxWeight), "Must be positive");
            if (NetworkSettings == null) Invalid(nameof(NetworkSettings), "Settings are required");
            if (CppnSettings == null) Invalid(nameof(CppnSettings), "Settings are required");

            foreach (SubstrateConnection connection in LayerConnections)
            {
                if (connection.From < 0 || connection.To >= Layers.Count || connection.From >= connection.To)
                    Invalid(nameof(LayerConnections), $"Layers {connection.From} to {connection.To} cannot be connected: connections go forward between existing layers");
            }

            if (LayerConnections.Distinct().Count() != LayerConnections.Count)
                Invalid(nameof(LayerConnections), "A pair of layers is connected twice");
        }

        /// <summary>
        /// Throws <see cref="ArgumentOutOfRangeException"/> naming the setting when <paramref name="condition"/> does not
        /// hold (also for NaN, since every comparison with NaN is false)
        /// </summary>
        private static void Check(bool condition, object value, string name, string message)
        {
            if (!condition) throw new ArgumentOutOfRangeException(name, value, message);
        }

        private static void Invalid(string name, string message)
        {
            throw new ArgumentException(message, name);
        }

        /// <summary>
        /// Trainable network of the substrate with the weights the CPPN gives
        /// </summary>
        public IGraphNetwork ToNetwork(IGenome cppn)
        {
            return NetworkFactory.BuildGraph(ToGraphSettings(cppn));
        }

        /// <summary>
        /// Inference-only network of the substrate with the weights the CPPN gives; safe to use from several threads
        /// </summary>
        public ICompactNetwork ToCompactNetwork(IGenome cppn)
        {
            return NetworkCompactor.CompactGraph(ToGraphSettings(cppn));
        }

        /// <summary>
        /// Describes the substrate network as a graph. Node ids: the inputs from 0, then the bias node, then the
        /// hidden and output layers in order. Connection ids number every possible connection, so a connection has the
        /// same id in the network of every CPPN; the bias connections follow them
        /// </summary>
        public GraphNetworkSettings ToGraphSettings(IGenome cppn)
        {
            ArgumentNullException.ThrowIfNull(cppn);
            return ToGraphSettings(cppn.ToCompactNetwork(CppnSettings));
        }

        /// <inheritdoc cref="ToGraphSettings(IGenome)"/>
        public GraphNetworkSettings ToGraphSettings(ICompactNetwork cppn)
        {
            ArgumentNullException.ThrowIfNull(cppn);
            Validate();
            if (cppn.InputCount != CppnInputCount || cppn.OutputCount != CppnOutputCount)
                throw new ArgumentException($"The CPPN of this substrate needs {CppnInputCount} inputs and {CppnOutputCount} outputs, "
                                            + $"not {cppn.InputCount} and {cppn.OutputCount}", nameof(cppn));

            uint[] firstIds = FirstNodeIds(out uint biasId);
            var settings = new GraphNetworkSettings
            {
                InputActivationType = InputActivation,
                HiddenActivationType = HiddenActivation,
                OutputActivationType = OutputActivation,
                OptimizerType = NetworkSettings.OptimizerType,
                LossType = NetworkSettings.LossType,
                LossOptions = NetworkSettings.LossOptions,
                OutputApplySoftMax = NetworkSettings.OutputApplySoftMax,
                IdentityGenerator = NetworkSettings.IdentityGenerator
            };

            AddNodes(settings, firstIds);
            uint id = AddConnections(settings, cppn, firstIds);
            if (Biases)
            {
                AddBiases(settings, cppn, firstIds, biasId, id);
            }

            return settings;
        }

        private void AddNodes(GraphNetworkSettings settings, uint[] firstIds)
        {
            for (int layer = 0; layer < Layers.Count; layer++)
            {
                NodeType type = NodeType.HIDDEN;
                if (layer == 0) type = NodeType.INPUT;
                else if (layer == Layers.Count - 1) type = NodeType.OUTPUT;

                for (int i = 0; i < Layers[layer].Count; i++)
                {
                    settings.Nodes.Add(new GraphNode(firstIds[layer] + (uint)i, type, Layers[layer].Activation));
                }
            }
        }

        /// <summary>
        /// Queries every possible connection and adds those that exist; returns the id after the last one
        /// </summary>
        private uint AddConnections(GraphNetworkSettings settings, ICompactNetwork cppn, uint[] firstIds)
        {
            var query = new float[CppnInputCount];
            var outputs = new float[CppnOutputCount];
            uint id = 0;

            foreach (SubstrateConnection connection in LayerConnections)
            {
                SubstrateLayer from = Layers[connection.From], to = Layers[connection.To];
                for (int t = 0; t < to.Count; t++)
                {
                    for (int s = 0; s < from.Count; s++, id++)
                    {
                        Query(cppn, from.Positions[s], to.Positions[t], query, outputs);
                        if (TryGetWeight(outputs, out float weight))
                        {
                            settings.Connections.Add(new GraphConnection(id, firstIds[connection.From] + (uint)s, firstIds[connection.To] + (uint)t, weight));
                        }
                    }
                }
            }

            return id;
        }

        /// <summary>
        /// Connects the bias node to every hidden and output node, with the bias output of the CPPN queried from the origin
        /// </summary>
        private void AddBiases(GraphNetworkSettings settings, ICompactNetwork cppn, uint[] firstIds, uint biasId, uint id)
        {
            var query = new float[CppnInputCount];
            var outputs = new float[CppnOutputCount];
            var origin = new float[Dimensions];

            settings.Nodes.Add(new GraphNode(biasId, NodeType.BIAS));
            for (int layer = 1; layer < Layers.Count; layer++)
            {
                for (int t = 0; t < Layers[layer].Count; t++, id++)
                {
                    Query(cppn, origin, Layers[layer].Positions[t], query, outputs);
                    settings.Connections.Add(new GraphConnection(id, biasId, firstIds[layer] + (uint)t, Clamp(outputs[1]) * MaxWeight));
                }
            }
        }

        /// <summary>
        /// Id of the first node of every layer; the bias node sits between the inputs and the first hidden layer
        /// </summary>
        private uint[] FirstNodeIds(out uint biasId)
        {
            var ids = new uint[Layers.Count];
            biasId = (uint)Layers[0].Count;
            uint next = biasId + 1;
            for (int layer = 1; layer < Layers.Count; layer++)
            {
                ids[layer] = next;
                next += (uint)Layers[layer].Count;
            }

            return ids;
        }

        private void Query(ICompactNetwork cppn, float[] source, float[] target, float[] query, float[] outputs)
        {
            source.CopyTo(query, 0);
            target.CopyTo(query, Dimensions);
            int next = 2 * Dimensions;
            float sum = 0;
            for (int i = 0; i < Dimensions; i++)
            {
                float difference = target[i] - source[i];
                sum += difference * difference;
                if (DeltaInputs) query[next + i] = difference;
            }

            if (DeltaInputs) next += Dimensions;
            if (DistanceInput) query[next] = MathF.Sqrt(sum);

            cppn.Propagate(query, outputs);
        }

        private bool TryGetWeight(float[] outputs, out float weight)
        {
            float value = Clamp(outputs[0]);

            if (LinkExpressionOutput)
            {
                weight = value * MaxWeight;
                return outputs[^1] > 0;
            }

            float magnitude = MathF.Abs(value);
            if (magnitude <= WeightThreshold)
            {
                weight = 0;
                return false;
            }

            weight = MathF.CopySign((magnitude - WeightThreshold) / (1 - WeightThreshold) * MaxWeight, value);
            return true;
        }

        /// <summary>
        /// Clamps to [-1, 1]; NaN becomes 0
        /// </summary>
        private static float Clamp(float value)
        {
            return float.IsNaN(value) ? 0 : Math.Clamp(value, -1f, 1f);
        }
    }
}
